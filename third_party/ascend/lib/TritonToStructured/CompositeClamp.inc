// A monotone unit-step quotient visits a contiguous interval of addresses,
// including after saturation. Read that exact interval once, then recover the
// original repeated lanes from the same private tensor. No edge GM reads or
// guard that requires the whole tile to lie inside the unclamped domain.
LogicalResult saturatedLoad(triton::LoadOp op, PatternRewriter &b,
                            AccessDomain &domain) {
  auto ptrType = dyn_cast<RankedTensorType>(op.getPtr().getType());
  if (!ptrType || ptrType.getRank() != 1)
    return failure();
  int64_t block = ptrType.getNumElements();
  auto ap = op.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!ap)
    return failure();
  auto ps = ap.getPtr().getDefiningOp<triton::SplatOp>();
  if (!ps || !isa<triton::PointerType>(ps.getSrc().getType()))
    return failure();
  Value q = ap.getOffset();
  std::optional<int64_t> lower, upper;
  for (unsigned depth = 0; depth < 2; ++depth) {
    Operation *def = q.getDefiningOp();
    if (!isa_and_nonnull<arith::MinSIOp, arith::MaxSIOp>(def))
      break;
    auto n = integer(def->getOperand(1));
    Value next = def->getOperand(0);
    if (!n) {
      n = integer(def->getOperand(0));
      next = def->getOperand(1);
    }
    if (!n || *n < 0)
      return failure();
    if (isa<arith::MinSIOp>(def)) {
      if (upper)
        return failure();
      upper = *n;
    } else {
      if (lower)
        return failure();
      lower = *n;
    }
    q = next;
  }
  if ((!lower && !upper) || (lower && upper && *lower > *upper))
    return failure();
  int64_t divisor = 1;
  Value x = q;
  if (auto d = q.getDefiningOp<arith::DivSIOp>()) {
    auto n = integer(d.getRhs());
    if (!n || *n <= 0)
      return failure();
    divisor = *n;
    x = d.getLhs();
  }
  RadixPlan coordinate;
  coordinate.block = block;
  if (!coordinate.coordinateValue(x))
    return failure();
  // D=1 has no div/rem node, so the outer generic walk may not have seen
  // this coordinate. Prove the actual pre-clamp expression in its original
  // width here as well; a final nonnegative clamp cannot prove no wrapping.
  SmallVector<coordinateProof::Guard> coordinateGuards;
  if (!coordinateProof::prove(x, true, coordinateGuards))
    return failure();
  auto mergedGuards = domain.guards;
  for (auto guard : coordinateGuards) {
    auto found = llvm::find_if(mergedGuards, [&](const Guard &old) {
      return old.scalar == guard.scalar;
    });
    if (found == mergedGuards.end())
      mergedGuards.push_back({guard.scalar, guard.lo, guard.hi});
    else {
      found->lo = std::max(found->lo, guard.lo);
      found->hi = std::min(found->hi, guard.hi);
      if (found->lo > found->hi) return failure();
    }
  }
  if (mergedGuards.size() > 6) return failure();
  struct Bound {
    Value scalar;
    int64_t constant = 0, scale = 1;
    bool upper;
  };
  SmallVector<Bound> bounds;
  unsigned nodes = 0;
  std::function<bool(Value)> parseMask = [&](Value v) -> bool {
    if (!v)
      return true;
    if (++nodes > 256)
      return false;
    if (auto n = integer(v)) {
      if (!*n)
        bounds.push_back({{}, 0, 1, true});
      return true;
    }
    if (auto a = v.getDefiningOp<arith::AndIOp>())
      return parseMask(a.getLhs()) && parseMask(a.getRhs());
    auto cmp = v.getDefiningOp<arith::CmpIOp>();
    if (!cmp || (cmp.getLhs() != x && cmp.getLhs() != q))
      return false;
    bool isUpper = cmp.getPredicate() == arith::CmpIPredicate::slt;
    if (!isUpper && cmp.getPredicate() != arith::CmpIPredicate::sge)
      return false;
    int64_t scale = cmp.getLhs() == q ? divisor : 1;
    if (auto n = integer(cmp.getRhs())) {
      __int128 limit = (__int128)*n * scale;
      if (limit < INT64_MIN || limit > INT64_MAX)
        return false;
      bounds.push_back({{}, (int64_t)limit, 1, isUpper});
      return true;
    }
    if (auto s = cmp.getRhs().getDefiningOp<triton::SplatOp>();
        s && scale == 1) {
      bounds.push_back({s.getSrc(), 0, 1, isUpper});
      return true;
    }
    return false;
  };
  if (!parseMask(op.getMask()))
    return failure();
  // Maximum number of distinct quotients in a tile, at any starting phase.
  // Cap by the address domain, not by D: D may be much larger than the tile.
  int64_t capacity = (block - 1) / divisor +
                     ((block - 1) % divisor != 0) + 1;
  if (lower && upper)
    capacity = std::min<__int128>(capacity,
                                 (__int128)*upper - *lower + 1);
  // Mask comparisons can make a clamp bound redundant before this matcher.
  // Retain their compile-time range information in the carrier budget, even
  // after that clamp node disappears. This is a bound on the union of active
  // addresses; dynamic mask bounds are simply left out of this static proof.
  __int128 minX = 0, maxX = INT64_MAX;
  if (!coordinate.origin) {
    minX = coordinate.constantOrigin;
    maxX = minX + block - 1;
  }
  for (auto bound : bounds) {
    if (bound.scalar) continue;
    if (bound.upper)
      maxX = std::min(maxX, (__int128)bound.constant - 1);
    else
      minX = std::max(minX, (__int128)bound.constant);
  }
  if (minX <= maxX) {
    __int128 minQ = minX / divisor, maxQ = maxX / divisor;
    if (lower) {
      minQ = std::max(minQ, (__int128)*lower);
      maxQ = std::max(maxQ, (__int128)*lower);
    }
    if (upper) {
      minQ = std::min(minQ, (__int128)*upper);
      maxQ = std::min(maxQ, (__int128)*upper);
    }
    capacity = std::min<__int128>(capacity, maxQ - minQ + 1);
  } else {
    // The generated exact empty-domain branch performs no read.
    capacity = 1;
  }
  if (capacity <= 0 || capacity > INT32_MAX ||
      (capacity > 2 && (__int128)(capacity - 2) * divisor > INT32_MAX))
    return failure();
  // No matching failure is possible past this transactional commit point.
  domain.guards = std::move(mergedGuards);
  Location loc = op.getLoc();
  Type it = elementType(x);
  auto c = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto toIndex = [&](Value v) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  };
  auto add = [&](Value a, Value z) -> Value {
    return b.createOrFold<arith::AddIOp>(loc, a, z);
  };
  auto sub = [&](Value a, Value z) -> Value {
    return b.createOrFold<arith::SubIOp>(loc, a, z);
  };
  auto min = [&](Value a, Value z) -> Value {
    return b.createOrFold<arith::MinSIOp>(loc, a, z);
  };
  auto max = [&](Value a, Value z) -> Value {
    return b.createOrFold<arith::MaxSIOp>(loc, a, z);
  };
  auto mixed = [&](Value v) -> OpFoldResult { return getAsOpFoldResult(v); };
  Value origin = coordinate.origin ? add(toIndex(coordinate.origin),
                                         c(coordinate.constantOrigin))
                                   : c(coordinate.constantOrigin);
  auto distance = [&](Value limit) -> Value {
    // The guarded original tile proves origin + block - 1 is representable.
    // Compare before selecting the difference so opposite signed extremes do
    // not turn a distant bound into a live interval after integer wrapping.
    Value before =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, limit, origin);
    Value after = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, limit,
                                          add(origin, c(block - 1)));
    Value n =
        b.create<arith::SelectOp>(loc, after, c(block), sub(limit, origin));
    return b.create<arith::SelectOp>(loc, before, c(0), n);
  };
  Value lo = c(0), hi = c(block);
  for (auto &bound : bounds) {
    Value limit = bound.scalar ? toIndex(bound.scalar) : c(bound.constant);
    // Static i64 bounds can lie on the opposite signed extreme from origin.
    if (!bound.scalar && !coordinate.origin) {
      __int128 distance = (__int128)bound.constant - coordinate.constantOrigin;
      limit = c(
          (int64_t)std::max<__int128>(0, std::min<__int128>(block, distance)));
    } else
      limit = distance(limit);
    if (bound.upper)
      hi = min(hi, limit);
    else
      lo = max(lo, limit);
  }
  hi = max(lo, hi);
  Type element = cast<RankedTensorType>(op.getType()).getElementType();
  auto positive = [&](Value count) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, count, c(0));
  };
  auto select = [&](Value condition, Value yes, Value no) -> Value {
    return b.create<arith::SelectOp>(loc, condition, yes, no);
  };
  auto quotient = [&](Value value) -> Value {
    return divisor == 1 ? value
                        : b.createOrFold<arith::DivSIOp>(loc, value, c(divisor));
  };
  auto saturate = [&](Value value) -> Value {
    if (lower) value = max(value, c(*lower));
    if (upper) value = min(value, c(*upper));
    return value;
  };
  Value active = positive(sub(hi, lo));
  // No unique tensor element exists when the logical domain is empty. Keep
  // all GM reads and UB extraction inside this exact nonempty branch; its
  // else returns the original other without reading any source address.
  auto nonempty = b.create<scf::IfOp>(loc, TypeRange{op.getType()}, active, true);
  b.setInsertionPointToStart(nonempty.thenBlock());
  // Choose in-range logical offsets BEFORE adding to origin. Empty intervals
  // can end one past INT64_MAX even though every original lane is representable.
  Value firstX = add(origin, select(active, lo, c(0)));
  Value lastX = add(origin, select(active, sub(hi, c(1)), c(0)));
  Value firstQ = saturate(quotient(firstX));
  Value lastQ = saturate(quotient(lastX));
  Value uniqueCount = select(active, add(sub(lastQ, firstQ), c(1)), c(0));
  auto shape = RankedTensorType::get({capacity}, it);
  auto splat = [&](Value value, int64_t size) -> Value {
    return b.create<triton::SplatOp>(
        loc, RankedTensorType::get({size}, value.getType()), value);
  };
  Value range = b.create<triton::MakeRangeOp>(
      loc, RankedTensorType::get({capacity}, b.getI32Type()), 0, capacity);
  if (it.isInteger(64))
    range = b.create<arith::ExtSIOp>(loc, shape, range);
  Value offset = b.create<arith::AddIOp>(
      loc, range, splat(b.create<arith::IndexCastOp>(loc, it, firstQ), capacity));
  Value pointer = splat(ps.getSrc(), capacity);
  pointer = b.create<triton::AddPtrOp>(loc, pointer.getType(), pointer, offset);
  Value mask = b.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::slt, range,
      splat(b.create<arith::IndexCastOp>(loc, it, uniqueCount), capacity));
  auto read = b.create<triton::LoadOp>(loc, pointer, mask, Value(), op.getCache(),
                                     op.getEvict(), false);
  read->setAttr("tts.composite", b.getUnitAttr());
  Value result = b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{block}, element);
  result.getDefiningOp()->setAttr("tts.composite_assembly", b.getUnitAttr());
  auto insert = [&](Value tensor, Value sourceOffset, Value start, Value count) {
    // A statically empty segment contributes no IR. Dynamic empty slices use
    // zero endpoints, avoiding one-past-end subviews in downstream lowering.
    if (auto n = integer(count); n && !*n) return;
    Value live = positive(count);
    SmallVector<OpFoldResult> sizes{mixed(count)}, strides{b.getIndexAttr(1)};
    Value part = b.create<tensor::ExtractSliceOp>(
        loc, tensor, SmallVector<OpFoldResult>{mixed(select(live, sourceOffset, c(0)))},
        sizes, strides);
    result = b.create<tensor::InsertSliceOp>(
        loc, part, result, SmallVector<OpFoldResult>{mixed(select(live, start, c(0)))},
        sizes, strides);
  };
  auto repeated = [&](Value index, Value start, Value count) {
    if (auto n = integer(count); n && !*n) return;
    Value value = b.create<tensor::ExtractOp>(loc, read.getResult(), ValueRange{index});
    insert(splat(value, block), c(0), start, count);
  };
  // Treat the first/last distinct addresses as the edges, including partial
  // quotient periods and saturation. Every strictly interior address repeats
  // exactly D times. This avoids a phase-shifted whole-tile broadcast/slice.
  Value logicalCount = sub(hi, lo);
  Value many = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                     uniqueCount, c(1));
  Value safeFirst = select(many, firstQ, c(0));
  Value safeLast = select(many, lastQ, c(0));
  Value safeLastX = select(many, lastX, c(0));
  auto mul = [&](Value a, Value z) -> Value {
    return b.createOrFold<arith::MulIOp>(loc, a, z);
  };
  // If many, the next/last boundaries lie inside the original valid interval,
  // hence (firstQ+1)*D and lastQ*D are representable. Select before arithmetic
  // so a singleton at INT64_MAX never evaluates (INT64_MAX+1)*D.
  Value nextBoundary = mul(add(safeFirst, c(1)), c(divisor));
  Value lastBoundary = mul(safeLast, c(divisor));
  Value head = select(many, sub(nextBoundary, firstX), logicalCount);
  Value tail = select(many, add(sub(safeLastX, lastBoundary), c(1)), c(0));
  // Explicit, mathematically redundant bounds expose the proven slice range
  // to the downstream destination-passing rewrite without new runtime guards.
  head = min(max(head, c(0)), c(block));
  tail = min(max(tail, c(0)), c(block));
  repeated(c(0), lo, head);
  if (capacity > 2) {
    int64_t interior = capacity - 2;
    // By construction interior*D < B, including B<D (where C<=2 and this
    // branch is absent). Never allocate a carrier proportional to a huge D.
    Value values = b.create<tensor::ExtractSliceOp>(
        loc, read.getResult(), SmallVector<OpFoldResult>{b.getIndexAttr(1)},
        SmallVector<OpFoldResult>{b.getIndexAttr(interior)},
        SmallVector<OpFoldResult>{b.getIndexAttr(1)});
    values = b.create<triton::ExpandDimsOp>(loc, values, 1);
    values = b.create<triton::BroadcastOp>(
        loc, RankedTensorType::get({interior, divisor}, element), values);
    values = b.create<tensor::CollapseShapeOp>(
        loc, values, ArrayRef<ReassociationIndices>{{0, 1}});
    Value middle = mul(min(max(sub(uniqueCount, c(2)), c(0)), c(interior)), c(divisor));
    insert(values, c(0), add(lo, head), middle);
  }
  if (capacity > 1)
    repeated(select(active, sub(uniqueCount, c(1)), c(0)), sub(hi, tail), tail);
  if (op.getMask() && op.getOther())
    result = b.create<arith::SelectOp>(loc, op.getMask(), result, op.getOther());
  b.create<scf::YieldOp>(loc, result);
  b.setInsertionPointToStart(nonempty.elseBlock());
  Value emptyResult = op.getOther();
  if (!emptyResult)
    emptyResult = b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{block}, element);
  b.create<scf::YieldOp>(loc, emptyResult);
  b.setInsertionPoint(op);
  b.replaceOp(op, nonempty.getResults());
  return success();
}
