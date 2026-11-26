// Normalize only modular, same-width tensor addition before interval analysis.
// (lane + splat(a)) + splat(b) is exactly lane + splat(a + b), including
// wrapping scalar a + b. The access-domain guard subsequently proves that the
// final coordinate, rather than either scalar component, is nonnegative and
// does not wrap across the tile. No mixed-width cast, multiply or subtraction
// is reassociated without proof, and the existing one-origin path is left
// untouched. A mixed-width exception below adds explicit original-width guards.
struct CompositeOriginGroup {
  RankedTensorType type;
  SmallVector<Value> scalars;
  Value varying;
  APInt constant;
  unsigned visits = 0;
  explicit CompositeOriginGroup(RankedTensorType type)
      : type(type), constant(type.getElementTypeBitWidth(), 0) {}

  bool collect(Value value) {
    if (++visits > 256 || value.getType() != type)
      return false;
    if (auto add = value.getDefiningOp<arith::AddIOp>()) {
      if (add.getOverflowFlags() == arith::IntegerOverflowFlags::none)
        return collect(add.getLhs()) && collect(add.getRhs());
    }
    if (auto splat = value.getDefiningOp<triton::SplatOp>()) {
      if (splat.getSrc().getType() != type.getElementType())
        return false;
      scalars.push_back(splat.getSrc());
      return true;
    }
    if (auto n = integer(value)) {
      constant += APInt(constant.getBitWidth(), *n, true);
      return true;
    }
    if (varying)
      return false;
    varying = value;
    return true;
  }
  bool matches(Value value) {
    return collect(value) && varying && scalars.size() > 1;
  }
};


// Detect only a single varying branch with multiple scalar origins in one
// additive tree. A signed widening of a mixed narrow add is the only new
// boundary crossed; scalar casts (including sext(wrap(a+b))) remain opaque.
bool mixedCompositeOrigins(Value value,
                           SmallVectorImpl<arith::ExtSIOp> &casts) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  auto wide = type ? dyn_cast<IntegerType>(type.getElementType()) : IntegerType();
  if (!wide || (wide.getWidth() != 32 && wide.getWidth() != 64)) return false;
  unsigned scalars = 0, varying = 0, visits = 0;
  std::function<bool(Value)> collect = [&](Value v) {
    if (++visits > 256 || v.getType() != type) return false;
    if (auto add = v.getDefiningOp<arith::AddIOp>();
        add && add.getOverflowFlags() == arith::IntegerOverflowFlags::none)
      return collect(add.getLhs()) && collect(add.getRhs());
    if (auto splat = v.getDefiningOp<triton::SplatOp>()) {
      if (splat.getSrc().getType() != wide) return false;
      ++scalars; return true;
    }
    if (integer(v)) return true;
    if (auto ext = v.getDefiningOp<arith::ExtSIOp>()) {
      auto narrow = dyn_cast<RankedTensorType>(ext.getIn().getType());
      auto element = narrow ? dyn_cast<IntegerType>(narrow.getElementType())
                            : IntegerType();
      if (element && (element.getWidth() == 32 || element.getWidth() == 64) &&
          element.getWidth() < wide.getWidth() && narrow.getShape() == type.getShape()) {
        CompositeOriginGroup group(narrow);
        if (group.collect(ext.getIn()) && group.varying && !group.scalars.empty()) {
          scalars += group.scalars.size();
          ++varying; casts.push_back(ext); return true;
        }
      }
    }
    ++varying; return true;
  };
  return collect(value) && scalars > 1 && varying == 1 && !casts.empty();
}

Value compositeOriginSum(const CompositeOriginGroup &group, Location loc,
                         PatternRewriter &b) {
  Value sum = group.scalars.front();
  for (Value scalar : llvm::drop_begin(group.scalars))
    sum = b.create<arith::AddIOp>(loc, sum, scalar);
  if (!group.constant.isZero()) {
    Value offset = b.create<arith::ConstantOp>(
        loc, IntegerAttr::get(group.type.getElementType(), group.constant));
    sum = b.create<arith::AddIOp>(loc, sum, offset);
  }
  return sum;
}

// Speculate in a separate private block. The same-width regrouping is modularly
// exact, but distributing sext additionally requires the regrouped narrow sum
// itself not to wrap. Checking only the original association is insufficient
// when a nonzero varying term cancels an overflowing scalar-only sum.
bool widenCompositeOrigin(arith::ExtSIOp ext, PatternRewriter &b,
                          SmallVectorImpl<Guard> &guards) {
  auto narrow = cast<RankedTensorType>(ext.getIn().getType());
  auto wide = cast<RankedTensorType>(ext.getType());
  CompositeOriginGroup group(narrow);
  if (!group.collect(ext.getIn()) || !group.varying || group.scalars.empty())
    return false;
  SmallVector<coordinateProof::Guard> proof;
  if (!coordinateProof::prove(ext.getIn(), false, proof)) return false;
  Block staged;
  PatternRewriter local(b.getContext());
  local.setInsertionPointToEnd(&staged);
  Value sum = compositeOriginSum(group, ext.getLoc(), local);
  Value origin = local.create<triton::SplatOp>(ext.getLoc(), narrow, sum);
  Value regrouped = local.create<arith::AddIOp>(ext.getLoc(), group.varying, origin);
  if (!coordinateProof::prove(regrouped, false, proof)) return false;
  SmallVector<Guard> merged(guards.begin(), guards.end());
  for (auto guard : proof) {
    auto old = llvm::find_if(merged, [&](const Guard &g) { return g.scalar == guard.scalar; });
    if (old == merged.end()) merged.push_back({guard.scalar, guard.lo, guard.hi});
    else {
      old->lo = std::max(old->lo, guard.lo); old->hi = std::min(old->hi, guard.hi);
      if (old->lo > old->hi) return false;
    }
  }
  if (merged.size() > 6) return false;
  Value varying = local.create<arith::ExtSIOp>(ext.getLoc(), wide, group.varying);
  Value scalar = local.create<arith::ExtSIOp>(ext.getLoc(), wide.getElementType(), sum);
  Value scalarTensor = local.create<triton::SplatOp>(ext.getLoc(), wide, scalar);
  Value result = local.create<arith::AddIOp>(ext.getLoc(), varying, scalarTensor);
  // The regrouped proof-only tensor is not used by the committed candidate.
  local.eraseOp(regrouped.getDefiningOp());
  local.eraseOp(origin.getDefiningOp());
  while (!staged.empty()) b.moveOpBefore(&staged.front(), ext);
  b.replaceOp(ext, result);
  guards.assign(merged.begin(), merged.end());
  return true;
}

bool hasCompositeOrigins(Value pointer, Value mask) {
  SmallVector<Value> pending{pointer};
  if (mask)
    pending.push_back(mask);
  llvm::DenseMap<Value, bool> visited;
  unsigned budget = 256;
  while (!pending.empty()) {
    Value value = pending.pop_back_val();
    if (!visited.try_emplace(value, true).second)
      continue;
    if (!budget--)
      return false;
    auto *op = value.getDefiningOp();
    if (!op || !isMemoryEffectFree(op) || op->getNumRegions())
      continue;
    if (isa<arith::AddIOp>(op)) {
      auto type = dyn_cast<RankedTensorType>(value.getType());
      auto element = type ? dyn_cast<IntegerType>(type.getElementType())
                          : IntegerType();
      if (element && (element.getWidth() == 32 || element.getWidth() == 64) &&
          CompositeOriginGroup(type).matches(value))
        return true;
      SmallVector<arith::ExtSIOp> casts;
      if (mixedCompositeOrigins(value, casts)) return true;
    }
    pending.append(op->operand_begin(), op->operand_end());
  }
  return false;
}

// Both roots have already been copied with one IRMapping. Rewriting their
// shared additive producers here therefore gives pointer and mask the same
// normalized coordinate. All changes remain in the private transaction.
void normalizeCompositeOrigins(Block &scratch, Value &pointer, Value &mask,
                               PatternRewriter &b,
                               SmallVectorImpl<Guard> &guards) {
  SmallVector<arith::AddIOp> adds;
  for (Operation &op : scratch)
    if (auto add = dyn_cast<arith::AddIOp>(op))
      adds.push_back(add);
  for (arith::AddIOp add : adds) {
    auto type = dyn_cast<RankedTensorType>(add.getType());
    auto element = type ? dyn_cast<IntegerType>(type.getElementType())
                        : IntegerType();
    if (!element || (element.getWidth() != 32 && element.getWidth() != 64))
      continue;
    SmallVector<arith::ExtSIOp> casts;
    if (mixedCompositeOrigins(add.getResult(), casts))
      for (auto ext : casts)
        (void)widenCompositeOrigin(ext, b, guards);
    CompositeOriginGroup group(type);
    if (!group.matches(add.getResult()))
      continue;
    b.setInsertionPoint(add);
    Value sum = compositeOriginSum(group, add.getLoc(), b);
    Value origin = b.create<triton::SplatOp>(add.getLoc(), type, sum);
    Value coordinate =
        b.create<arith::AddIOp>(add.getLoc(), group.varying, origin);
    if (pointer == add.getResult())
      pointer = coordinate;
    if (mask == add.getResult())
      mask = coordinate;
    b.replaceOp(add, coordinate);
  }
  b.setInsertionPointToEnd(&scratch);
}

// Domain guards may refer to the scalar sum just created in scratch. Validate
// its complete scalar dependency DAG before committing, then move it before
// the outer scf.if. Never lift a tensor producer or an operation from a nested
// region; a rejected candidate must leave the original block unchanged.
bool compositeGuardScalars(ArrayRef<Guard> guards, Block &scratch,
                           SmallVectorImpl<Operation *> &ordered) {
  llvm::DenseMap<Operation *, bool> visited;
  unsigned budget = 256;
  std::function<bool(Value)> visit = [&](Value value) {
    if (isa<ShapedType>(value.getType()))
      return false;
    auto *op = value.getDefiningOp();
    if (!op)
      return true;
    if (op->getBlock() != &scratch) {
      for (Operation *ancestor = op->getParentOp(); ancestor;
           ancestor = ancestor->getParentOp())
        if (ancestor->getBlock() == &scratch)
          return false;
      return true;
    }
    if (!visited.try_emplace(op, true).second)
      return true;
    if (!budget-- || !isMemoryEffectFree(op) || op->getNumRegions())
      return false;
    for (Value result : op->getResults())
      if (isa<ShapedType>(result.getType()))
        return false;
    for (Value arg : op->getOperands())
      if (!visit(arg))
        return false;
    ordered.push_back(op);
    return true;
  };
  for (const Guard &guard : guards)
    if (!visit(guard.scalar))
      return false;
  return true;
}
