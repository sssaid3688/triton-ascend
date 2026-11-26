// A segmented quotient load expands a short row vector and then copies the
// expanded body into its output. Broadcast directly into the valid destination
// slice instead. The guard and masked source reads remain in place, and only
// valid rows are expanded; neither padding nor other values are overwritten.
namespace {
// This scope is deliberately limited to newly accepted composite fast paths.
// An original fallback under the same guard must retain its old lowering.
static bool inCompositeFastPath(Operation *op) {
  if (op->hasAttr("tts.composite_piece"))
    return true;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    auto branch = dyn_cast<scf::IfOp>(parent);
    if (branch && branch->hasAttr("tts.composite_guard"))
      return branch.getThenRegion().isAncestor(op->getParentRegion());
  }
  return false;
}

// Prove that replacing unspecified empty-tensor lanes does not introduce a
// previously unobserved poison-producing arithmetic expression. Only shape
// views/broadcasts of constants or a private copy-filled load buffer qualify.
static bool compositeCopyValue(Value value, unsigned budget = 64) {
  if (!budget)
    return false;
  Operation *def = value.getDefiningOp();
  if (!def)
    return false;
  if (auto constant = dyn_cast<arith::ConstantOp>(def))
    return isa<DenseElementsAttr>(constant.getValue());
  if (auto fill = dyn_cast<linalg::FillOp>(def))
    return fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>() &&
           fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
  if (auto broadcast = dyn_cast<linalg::BroadcastOp>(def))
    return compositeCopyValue(broadcast.getInput(), budget - 1);
  if (isa<tensor::ReshapeOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp>(def))
    return compositeCopyValue(def->getOperand(0), budget - 1);
  auto tensor = dyn_cast<bufferization::ToTensorOp>(def);
  if (!tensor)
    return false;
  auto allocation = tensor->getOperand(0).getDefiningOp<memref::AllocOp>();
  if (!allocation || allocation->getBlock() != tensor->getBlock())
    return false;
  bool copied = false;
  std::function<bool(Value)> privateUses = [&](Value buffer) {
    if (!budget)
      return false;
    --budget;
    for (Operation *user : buffer.getUsers()) {
      if (user == tensor.getOperation())
        continue;
      if (isa<memref::SubViewOp, memref::CastOp>(user)) {
        if (!privateUses(user->getResult(0)))
          return false;
        continue;
      }
      auto copy = dyn_cast<memref::CopyOp>(user);
      if (!copy || copy.getTarget() != buffer ||
          copy->getBlock() != tensor->getBlock() ||
          !copy->isBeforeInBlock(tensor))
        return false;
      copied = true;
    }
    return true;
  };
  return privateUses(allocation) && copied;
}

// Inserting an extracted slice at exactly its original coordinates into a
// private empty tensor need not copy it. The inserted lanes are identical;
// all other lanes were unspecified and may take the existing source values.
// Static overall shapes are required: equal dynamic types are insufficient.
struct CompositeIdentityAssembly : OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(tensor::InsertSliceOp insert,
                               PatternRewriter &rewriter) const override {
    if (!inCompositeFastPath(insert) || !insert.getType().hasStaticShape())
      return failure();
    auto empty = insert.getDest().getDefiningOp<tensor::EmptyOp>();
    auto extract = insert.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    if (!empty || !empty->hasOneUse() || !extract || !extract->hasOneUse() ||
        extract.getSourceType() != insert.getDestType() ||
        extract.getType().getRank() != extract.getSourceType().getRank() ||
        insert.getSourceType().getRank() != insert.getDestType().getRank() ||
        extract.getMixedOffsets() != insert.getMixedOffsets() ||
        extract.getMixedSizes() != insert.getMixedSizes() ||
        extract.getMixedStrides() != insert.getMixedStrides() ||
        !compositeCopyValue(extract.getSource()))
      return failure();
    rewriter.replaceOp(insert, extract.getSource());
    rewriter.eraseOp(extract);
    rewriter.eraseOp(empty);
    return success();
  }
};

// Only move pure tensor initializers whose complete result is used in the
// fallback. Existing memory operations and the order of else effects stay put.
// A fresh empty tensor in the else region preserves private buffer ownership.
struct CompositeSinkFallbackFill : OpRewritePattern<scf::IfOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(scf::IfOp branch,
                               PatternRewriter &rewriter) const override {
    if (!branch->hasAttr("tts.composite_guard") ||
        branch.getElseRegion().empty())
      return failure();
    unsigned budget = 256;
    for (Operation *candidate = branch->getPrevNode(); candidate && budget--;
         candidate = candidate->getPrevNode()) {
      auto fill = dyn_cast<linalg::FillOp>(candidate);
      if (!fill || fill->getNumResults() != 1 ||
          !isa<RankedTensorType>(fill.getOutputs()[0].getType()) ||
          fill->use_empty())
        continue;
      auto empty = fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>();
      if (!empty || !llvm::all_of(fill->getUsers(), [&](Operation *user) {
            return branch.getElseRegion().isAncestor(user->getParentRegion());
          }))
        continue;
      rewriter.setInsertionPointToStart(branch.elseBlock());
      IRMapping mapping;
      Value privateEmpty = rewriter.clone(*empty, mapping)->getResult(0);
      rewriter.moveOpAfter(fill, privateEmpty.getDefiningOp());
      rewriter.modifyOpInPlace(fill, [&] {
        fill->setOperand(fill->getNumOperands() - 1, privateEmpty);
      });
      // The moved fill is not the pattern root. Notify the greedy driver so
      // it revisits this guard and sinks any remaining fallback initializers.
      rewriter.modifyOpInPlace(branch, [] {});
      return success();
    }
    return failure();
  }
};

struct CompositeBroadcastAssembly : OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  struct Interval { int64_t lo, hi; };
  static Interval typeRange(Type type) {
    auto integer = dyn_cast<IntegerType>(type);
    unsigned width = integer ? integer.getWidth() : 64;
    if (width >= 64)
      return {INT64_MIN, INT64_MAX};
    return {-(int64_t(1) << (width - 1)), (int64_t(1) << (width - 1)) - 1};
  }
  // A bounded, conservative range proof. Unknown or possibly wrapping
  // arithmetic returns the entire original integer range. In particular,
  // rows*columns being a legal slice is never used as an overflow proof.
  static Interval range(Value value, unsigned &budget) {
    Interval unknown = typeRange(value.getType());
    if (!budget)
      return unknown;
    --budget;
    if (auto constant = getConstantIntValue(value))
      return {*constant, *constant};
    auto fit = [&](const __int128 lo, const __int128 hi) -> Interval {
      return lo < unknown.lo || hi > unknown.hi
          ? unknown : Interval{(int64_t)lo, (int64_t)hi};
    };
    Operation *op = value.getDefiningOp();
    if (!op)
      return unknown;
    if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(op)) {
      auto input = range(op->getOperand(0), budget);
      return fit(input.lo, input.hi);
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto a = range(select.getTrueValue(), budget);
      auto b = range(select.getFalseValue(), budget);
      return {std::min(a.lo, b.lo), std::max(a.hi, b.hi)};
    }
    if (op->getNumOperands() != 2)
      return unknown;
    auto a = range(op->getOperand(0), budget);
    auto b = range(op->getOperand(1), budget);
    if (isa<arith::MinSIOp>(op))
      return {std::min(a.lo, b.lo), std::min(a.hi, b.hi)};
    if (isa<arith::MaxSIOp>(op))
      return {std::max(a.lo, b.lo), std::max(a.hi, b.hi)};
    if (isa<arith::AddIOp>(op))
      return fit((__int128)a.lo + b.lo, (__int128)a.hi + b.hi);
    if (isa<arith::SubIOp>(op)) {
      if (op->getOperand(0) == op->getOperand(1))
        return {0, 0};
      // Interval arithmetic alone loses the correlation in
      // length - select(test, min(length, edge), 0). Prove this common
      // bounded-subtraction relation structurally, independent of shapes.
      auto lhs = op->getOperand(0);
      std::function<bool(Value, unsigned)> atMost = [&](Value rhs, unsigned depth) {
        if (!depth) return false;
        if (rhs == lhs) return true;
        if (auto n = getConstantIntValue(rhs)) return *n <= a.lo;
        if (auto minimum = rhs.getDefiningOp<arith::MinSIOp>())
          return atMost(minimum.getLhs(), depth - 1) ||
                 atMost(minimum.getRhs(), depth - 1);
        if (auto select = rhs.getDefiningOp<arith::SelectOp>())
          return atMost(select.getTrueValue(), depth - 1) &&
                 atMost(select.getFalseValue(), depth - 1);
        return false;
      };
      if (a.lo >= 0 && b.lo >= 0 && atMost(op->getOperand(1), 16))
        return {0, a.hi};
      return fit((__int128)a.lo - b.hi, (__int128)a.hi - b.lo);
    }
    if (isa<arith::MulIOp>(op)) {
      __int128 products[] = {(__int128)a.lo * b.lo, (__int128)a.lo * b.hi,
                             (__int128)a.hi * b.lo, (__int128)a.hi * b.hi};
      auto bounds = std::minmax_element(products, products + 4);
      return fit(*bounds.first, *bounds.second);
    }
    if (b.lo != b.hi || b.lo <= 0)
      return unknown;
    int64_t divisor = b.lo;
    if (isa<arith::DivSIOp>(op))
      return {a.lo / divisor, a.hi / divisor};
    if (isa<arith::CeilDivSIOp>(op))
      return {a.lo / divisor + (a.lo % divisor > 0),
              a.hi / divisor + (a.hi % divisor > 0)};
    if (isa<arith::FloorDivSIOp>(op))
      return {a.lo / divisor - (a.lo % divisor < 0),
              a.hi / divisor - (a.hi % divisor < 0)};
    if (isa<arith::RemSIOp>(op))
      return {a.lo >= 0 ? 0 : -(divisor - 1),
              a.hi <= 0 ? 0 : divisor - 1};
    return unknown;
  }
  // hasOneUse alone does not establish ownership: a tensor view can still
  // alias an external to_tensor buffer. Only an allocation rooted tensor
  // assembly may cross the writable to_buffer/to_tensor boundary below.
  // Earlier tensor values may remain live; One-Shot Bufferize sees the write
  // at to_buffer and preserves their value semantics with its alias analysis.
  static bool hasPrivateTensorRoot(Value value) {
    for (unsigned depth = 0; depth < 64; ++depth) {
      if (value.getDefiningOp<tensor::EmptyOp>())
        return true;
      // Immutable constants have no external mutable buffer alias. A writable
      // to_buffer (or an earlier insert) forces their storage out-of-place
      // during bufferization; it never permits writing the constant storage.
      if (auto constant = value.getDefiningOp<arith::ConstantOp>();
          constant && isa<DenseElementsAttr>(constant.getValue()))
        return true;
      if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
        value = fill.getOutputs()[0];
        continue;
      }
      if (auto insert = value.getDefiningOp<tensor::InsertSliceOp>()) {
        if (!value.hasOneUse())
          return false;
        value = insert.getDest();
        continue;
      }
      return false;
    }
    return false;
  }

  struct DirectPiece {
    tensor::InsertSliceOp insert;
    tensor::ExtractSliceOp extract;
    tensor::CollapseShapeOp collapse;
    linalg::FillOp fill;
    linalg::BroadcastOp broadcast;
    tensor::ExtractOp endpoint;
    Value scalar, count, rows;
    std::optional<int64_t> countConstant, rowsConstant;
    int64_t columns = 1, capacity = 0;
    Operation *producer() {
      return fill ? fill.getOperation() : broadcast.getOperation();
    }
  };

  static bool analyzeDirect(DirectPiece &piece) {
    auto insert = piece.insert;
    auto root = insert.getDest().getDefiningOp<tensor::EmptyOp>();
    bool markedRoot = root && root->hasAttr("tts.composite_assembly");
    if ((!inCompositeFastPath(insert) && !markedRoot) ||
        insert.getDestType().getRank() != 1 ||
        !insert.getDestType().hasStaticShape() ||
        !insert.getDest().hasOneUse())
      return false;
    piece.extract = insert.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    auto extract = piece.extract;
    if (!extract || !extract->hasOneUse() ||
        extract.getSourceType().getRank() != 1 ||
        extract.getType().getRank() != 1 ||
        !extract.getSourceType().hasStaticShape() ||
        !isZero(extract.getMixedOffsets()[0]) ||
        !isOne(extract.getMixedStrides()[0]) ||
        !isOne(insert.getMixedStrides()[0]) ||
        extract.getMixedSizes() != insert.getMixedSizes())
      return false;
    piece.fill = extract.getSource().getDefiningOp<linalg::FillOp>();
    piece.collapse = extract.getSource().getDefiningOp<tensor::CollapseShapeOp>();
    piece.broadcast = piece.collapse
        ? piece.collapse.getSrc().getDefiningOp<linalg::BroadcastOp>()
        : linalg::BroadcastOp();
    if (bool(piece.fill) == bool(piece.broadcast)) return false;
    if (!piece.producer()->hasOneUse() ||
        piece.producer()->getBlock() != insert->getBlock()) return false;
    piece.capacity = extract.getSourceType().getDimSize(0);
    if (piece.fill) {
      if (piece.fill.getInputs().size() != 1 ||
          piece.fill.getOutputs().size() != 1) return false;
      piece.scalar = piece.fill.getInputs()[0];
      piece.endpoint = piece.scalar.getDefiningOp<tensor::ExtractOp>();
      if (piece.endpoint && (!piece.endpoint->hasOneUse() ||
                            piece.endpoint->getBlock() != insert->getBlock()))
        return false;
    } else {
      auto input = dyn_cast<RankedTensorType>(piece.broadcast.getInput().getType());
      if (!piece.collapse->hasOneUse() ||
          piece.collapse.getSrcType().getRank() != 2 ||
          !piece.collapse.getSrcType().hasStaticShape() || !input ||
          input.getRank() != 1 || !input.hasStaticShape() ||
          piece.broadcast.getDimensions() != ArrayRef<int64_t>{1}) return false;
      piece.columns = piece.collapse.getSrcType().getDimSize(1);
      piece.capacity = piece.collapse.getSrcType().getDimSize(0);
      if (input.getDimSize(0) != piece.capacity) return false;
    }
    if (piece.columns <= 0 || piece.capacity <= 0 ||
        piece.capacity > INT64_MAX / piece.columns) return false;
    piece.countConstant = getConstantIntValue(extract.getMixedSizes()[0]);
    piece.count = dyn_cast<Value>(extract.getMixedSizes()[0]);
    piece.rows = piece.count;
    if (piece.countConstant) {
      if (*piece.countConstant < 0 || *piece.countConstant % piece.columns)
        return false;
      piece.rowsConstant = *piece.countConstant / piece.columns;
      if (*piece.rowsConstant > piece.capacity) return false;
    } else {
      if (!piece.count) return false;
      if (piece.columns != 1) {
        auto product = piece.count.getDefiningOp<arith::MulIOp>();
        if (!product) return false;
        if (getConstantIntValue(product.getLhs()) == piece.columns)
          piece.rows = product.getRhs();
        else if (getConstantIntValue(product.getRhs()) == piece.columns)
          piece.rows = product.getLhs();
        else return false;
      }
      unsigned budget = 256;
      auto bounded = range(piece.rows, budget);
      // No guessed shape invariant: an unproved prefix keeps the old lowering.
      if (bounded.lo < 0 || bounded.hi > piece.capacity) return false;
    }
    return true;
  }

  // Restore the complete private insert chain through one buffer and one final
  // to_tensor. Multiple restrict to_tensor bridges to the same allocation are
  // deliberately never introduced, even transiently between greedy rewrites.
  LogicalResult rewriteDirect(tensor::InsertSliceOp insert,
                              PatternRewriter &rewriter) const {
    // The current Ascend backend has been checked for these buffer-semantic
    // fill/broadcast types. BF16 legalization does not support this broadcast
    // form; other element types keep the original tensor restoration as well.
    // This is only an assembly optimization, not a single-read eligibility gate.
    Type element = insert.getType().getElementType();
    if (!element.isF16() && !element.isF32()) return failure();
    // Start at the private root, not midway through a chain. A previous tensor
    // assembly is left to its own lowering rather than claiming buffer aliases.
    if (insert.getDest().getDefiningOp<tensor::InsertSliceOp>() ||
        !hasPrivateTensorRoot(insert.getDest())) return failure();
    SmallVector<DirectPiece> pieces;
    auto current = insert;
    for (unsigned budget = 8; budget; --budget) {
      DirectPiece piece;
      piece.insert = current;
      if (!analyzeDirect(piece)) return failure();
      pieces.push_back(piece);
      if (!current->hasOneUse()) break;
      auto next = dyn_cast<tensor::InsertSliceOp>(*current->getUsers().begin());
      if (!next || next.getDest() != current.getResult() ||
          next->getBlock() != insert->getBlock()) break;
      if (budget == 1) return failure();
      current = next;
    }
    auto last = pieces.back().insert;
    // Pure tensor computations can move, actual reads/writes cannot. This also
    // prevents sinking an endpoint extraction across a mutation of a buffer
    // exposed by to_tensor. The unique GM load/copy stays at its old position.
    for (auto &piece : pieces) {
      Operation *first = piece.endpoint ? piece.endpoint.getOperation()
                                        : piece.producer();
      if (!first->isBeforeInBlock(last)) return failure();
      for (Operation *op = first; op != last; op = op->getNextNode())
        if (!op || !isMemoryEffectFree(op)) return failure();
    }
    Location loc = insert.getLoc();
    rewriter.setInsertionPoint(last);
    Value output = rewriter.create<bufferization::ToBufferOp>(
        loc, MemRefType::get(insert.getType().getShape(), element), insert.getDest());
    for (auto &piece : pieces) {
      Value rows = piece.rows, count = piece.count;
      if (piece.rowsConstant)
        rows = rewriter.create<arith::ConstantIndexOp>(loc, *piece.rowsConstant);
      if (!count)
        count = rewriter.create<arith::ConstantIndexOp>(loc, *piece.countConstant);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value live = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, rows, zero);
      auto branch = rewriter.create<scf::IfOp>(loc, live, false);
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(branch.thenBlock());
      if (piece.fill) {
        Value scalar = piece.scalar;
        // A masked unique load may have no initialized elements. Do not read
        // even its first UB element unless this endpoint contributes lanes.
        if (piece.endpoint)
          scalar = rewriter.clone(*piece.endpoint)->getResult(0);
        Value target = rewriter.create<memref::SubViewOp>(
            loc, output, piece.insert.getMixedOffsets(),
            SmallVector<OpFoldResult>{count},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(1)});
        rewriter.create<linalg::FillOp>(loc, ValueRange{scalar}, ValueRange{target});
      } else {
        auto input = cast<RankedTensorType>(piece.broadcast.getInput().getType());
        // The backend requires an identity source layout here. Bufferization
        // may copy at most the short unique-address vector; it must not copy a
        // restored B-element carrier merely to remove a dynamic source offset.
        Value sourceBuffer = rewriter.create<bufferization::ToBufferOp>(
            loc, MemRefType::get(input.getShape(), element),
            piece.broadcast.getInput());
        sourceBuffer.getDefiningOp()->setAttr("read_only", rewriter.getUnitAttr());
        Value source = rewriter.create<memref::SubViewOp>(
            loc, sourceBuffer, SmallVector<OpFoldResult>{rewriter.getIndexAttr(0)},
            SmallVector<OpFoldResult>{rows},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(1)});
        auto matrix = MemRefType::get({ShapedType::kDynamic, piece.columns}, element,
            StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                                  {piece.columns, 1}));
        Value target = rewriter.create<memref::ReinterpretCastOp>(
            loc, matrix, output, piece.insert.getMixedOffsets()[0],
            SmallVector<OpFoldResult>{rows, rewriter.getIndexAttr(piece.columns)},
            SmallVector<OpFoldResult>{rewriter.getIndexAttr(piece.columns), rewriter.getIndexAttr(1)});
        rewriter.create<linalg::BroadcastOp>(loc, source, target, ArrayRef<int64_t>{1});
      }
    }
    Value result = rewriter.create<bufferization::ToTensorOp>(
        loc, insert.getType(), output, true, true);
    rewriter.replaceAllUsesWith(last.getResult(), result);
    for (auto &piece : llvm::reverse(pieces)) {
      rewriter.eraseOp(piece.insert);
      rewriter.eraseOp(piece.extract);
      if (piece.collapse) rewriter.eraseOp(piece.collapse);
      rewriter.eraseOp(piece.producer());
      if (piece.endpoint) rewriter.eraseOp(piece.endpoint);
    }
    return success();
  }
  LogicalResult matchAndRewrite(tensor::InsertSliceOp insert,
                                PatternRewriter &rewriter) const override {
    if (succeeded(rewriteDirect(insert, rewriter))) return success();
    if (!insert->hasAttr("tts.composite_piece") ||
        insert.getDestType().getRank() != 1 ||
        !insert.getDestType().hasStaticShape() ||
        !hasPrivateTensorRoot(insert.getDest()))
      return failure();
    auto extract = insert.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    if (!extract || !extract->hasOneUse() ||
        extract.getSourceType().getRank() != 1 ||
        !isZero(extract.getMixedOffsets()[0]) ||
        !isOne(extract.getMixedStrides()[0]) ||
        !isOne(insert.getMixedStrides()[0]) ||
        extract.getMixedSizes() != insert.getMixedSizes())
      return failure();
    auto collapse = extract.getSource().getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapse || !collapse->hasOneUse() ||
        collapse.getSrcType().getRank() != 2 ||
        !collapse.getSrcType().hasStaticShape())
      return failure();
    auto branch = collapse.getSrc().getDefiningOp<scf::IfOp>();
    if (!branch || branch.getNumResults() != 1 || !branch->hasOneUse() ||
        branch->getBlock() != insert->getBlock())
      return failure();
    auto cmp = branch.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sgt ||
        !matchPattern(cmp.getRhs(), m_Zero()))
      return failure();
    Value rows = cmp.getLhs();
    int64_t columns = collapse.getSrcType().getDimSize(1);
    int64_t capacity = collapse.getSrcType().getDimSize(0);
    if (columns <= 0 || capacity <= 0 || capacity > INT64_MAX / columns)
      return failure();
    auto size = dyn_cast<Value>(extract.getMixedSizes()[0]);
    auto product = size ? size.getDefiningOp<arith::MulIOp>() : arith::MulIOp();
    if (!product ||
        !((product.getLhs() == rows &&
           getConstantIntValue(product.getRhs()) == columns) ||
          (product.getRhs() == rows &&
           getConstantIntValue(product.getLhs()) == columns)))
      return failure();
    auto yield = cast<scf::YieldOp>(branch.thenBlock()->getTerminator());
    auto broadcast = yield.getOperand(0).getDefiningOp<linalg::BroadcastOp>();
    if (!broadcast || !broadcast->hasOneUse() ||
        broadcast->getBlock() != branch.thenBlock() ||
        broadcast->getNextNode() != yield.getOperation() ||
        broadcast.getDimensions() != ArrayRef<int64_t>{1} ||
        cast<RankedTensorType>(broadcast.getInput().getType()).getRank() != 1)
      return failure();
    // All new slice bounds and the destination must precede the old guard.
    auto available = [&](Value v) {
      auto *def = v.getDefiningOp();
      return !def || (def->getBlock() == branch->getBlock() &&
                      def->isBeforeInBlock(branch));
    };
    if (!insert.getDest().hasOneUse() || !available(insert.getDest()) ||
        !available(rows) || !available(size))
      return failure();
    for (auto offset : insert.getMixedOffsets())
      if (auto value = dyn_cast<Value>(offset); value && !available(value))
        return failure();

    // Keep the original false path, including its side effects and values.
    // The generated segmented case has zero rows there, but no assumption
    // about a possibly wrapped rows*columns product is needed by this rewrite.
    Location loc = insert.getLoc();
    rewriter.setInsertionPoint(branch);
    unsigned rangeBudget = 256;
    // The original condition already proves rows > 0 in the optimized arm.
    // If its upper bound cannot be proved, add an explicit carrier bound and
    // preserve the complete original computation in the fallback arm.
    auto rowRange = range(rows, rangeBudget);
    bool needsBound = rowRange.hi > capacity;
    Value condition = branch.getCondition();
    if (needsBound) {
      Value limit = rewriter.create<arith::ConstantIndexOp>(loc, capacity);
      Value bounded = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sle, rows, limit);
      condition = rewriter.create<arith::AndIOp>(loc, condition, bounded);
    }
    auto replacement = rewriter.create<scf::IfOp>(
        loc, TypeRange{insert.getType()}, condition, true);
    IRMapping mapping;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(replacement.thenBlock());
      for (Operation &op : branch.thenBlock()->without_terminator()) {
        if (&op == broadcast.getOperation())
          break;
        rewriter.clone(op, mapping);
      }
      SmallVector<OpFoldResult> zeros{rewriter.getIndexAttr(0)};
      SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1)};
      auto element = insert.getType().getElementType();
      auto inputType = cast<RankedTensorType>(broadcast.getInput().getType());
      Value sourceBuffer = rewriter.create<bufferization::ToBufferOp>(
          loc, MemRefType::get(inputType.getShape(), element),
          mapping.lookupOrDefault(broadcast.getInput()));
      sourceBuffer.getDefiningOp()->setAttr("read_only", rewriter.getUnitAttr());
      Value source = rewriter.create<memref::SubViewOp>(
          loc, sourceBuffer, zeros, SmallVector<OpFoldResult>{rows}, strides);
      Value output = rewriter.create<bufferization::ToBufferOp>(
          loc, MemRefType::get(insert.getType().getShape(), element), insert.getDest());
      auto matrix = MemRefType::get({ShapedType::kDynamic, columns}, element,
          StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                                {columns, 1}));
      Value destination = rewriter.create<memref::ReinterpretCastOp>(
          loc, matrix, output, insert.getMixedOffsets()[0],
          SmallVector<OpFoldResult>{rows, rewriter.getIndexAttr(columns)},
          SmallVector<OpFoldResult>{rewriter.getIndexAttr(columns), rewriter.getIndexAttr(1)});
      rewriter.create<linalg::BroadcastOp>(loc, source, destination, ArrayRef<int64_t>{1});
      Value result = rewriter.create<bufferization::ToTensorOp>(
          loc, insert.getType(), output, true, true);
      rewriter.create<scf::YieldOp>(loc, result);
      rewriter.setInsertionPointToStart(replacement.elseBlock());
      IRMapping falseMapping;
      if (needsBound) {
        rewriter.clone(*branch, falseMapping);
      } else {
        for (Operation &op : branch.elseBlock()->without_terminator())
          rewriter.clone(op, falseMapping);
        auto falseYield = cast<scf::YieldOp>(branch.elseBlock()->getTerminator());
        falseMapping.map(branch.getResult(0),
                         falseMapping.lookupOrDefault(falseYield.getOperand(0)));
      }
      if (!needsBound && rowRange.lo >= 0) {
        // Here !(rows > 0) and rows >= 0 imply exactly zero elements. Keep
        // original else effects above, but omit its unobservable body fill.
        rewriter.create<scf::YieldOp>(loc, insert.getDest());
      } else {
        rewriter.clone(*collapse, falseMapping);
        rewriter.clone(*extract, falseMapping);
        Operation *falseInsert = rewriter.clone(*insert, falseMapping);
        falseInsert->removeAttr("tts.composite_piece");
        rewriter.create<scf::YieldOp>(loc, falseInsert->getResult(0));
      }
    }
    rewriter.replaceOp(insert, replacement.getResults());
    rewriter.eraseOp(extract);
    rewriter.eraseOp(collapse);
    rewriter.eraseOp(branch);
    return success();
  }
};
} // namespace
