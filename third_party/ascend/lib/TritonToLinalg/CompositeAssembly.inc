// Forward each private load buffer into the final assembly buffer. Only the
// annotated, single-use insert chain emitted by composite radix lowering is
// eligible. Memory reads stay at their original program positions and retain
// their original masks; the intersection with the consumed slice may only
// remove unobservable reads. No destination is read or initialized.
namespace {
struct CompositeAssembly : OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern::OpRewritePattern;
  struct Piece {
    tensor::InsertSliceOp insert;
    tensor::ExtractSliceOp extract;
    bufferization::ToTensorOp tensor;
    memref::AllocOp allocation;
    memref::CopyOp copy;
    SmallVector<OpFoldResult> offsets, sizes;
    SmallVector<Operation *> views;
  };

  static bool analyze(Piece &piece) {
    piece.extract = piece.insert.getSource().getDefiningOp<tensor::ExtractSliceOp>();
    if (!piece.extract || !piece.extract->hasOneUse()) return false;
    for (auto stride : piece.extract.getMixedStrides())
      if (!isOne(stride)) return false;
    // The load carrier itself is not rank reduced. Rank reduction is allowed
    // when the one-dimensional boundary is inserted into a matrix row.
    if (piece.extract.getSourceType().getRank() != piece.extract.getType().getRank()) return false;
    piece.tensor = piece.extract.getSource().getDefiningOp<bufferization::ToTensorOp>();
    if (!piece.tensor || !piece.tensor->hasOneUse()) return false;
    piece.allocation = piece.tensor->getOperand(0).getDefiningOp<memref::AllocOp>();
    if (!piece.allocation || !piece.allocation.getType().hasStaticShape() ||
        piece.allocation->getBlock() != piece.insert->getBlock()) return false;
    auto rank = piece.allocation.getType().getRank();
    auto *ctx = piece.insert.getContext();
    auto attr = [&](int64_t n) -> OpFoldResult { return IntegerAttr::get(IndexType::get(ctx), n); };
    std::function<bool(Value, SmallVector<OpFoldResult>, SmallVector<OpFoldResult>)> users;
    users = [&](Value value, SmallVector<OpFoldResult> offsets, SmallVector<OpFoldResult> sizes) {
      for (Operation *user : value.getUsers()) {
        if (user == piece.tensor.getOperation()) continue;
        if (auto cast = dyn_cast<memref::CastOp>(user)) {
          if (cast.getType().getRank() != rank) return false;
          piece.views.push_back(user);
          if (!users(cast, offsets, sizes)) return false;
        } else if (auto view = dyn_cast<memref::SubViewOp>(user)) {
          if (view.getSource() != piece.allocation.getResult() ||
              view.getType().getRank() != rank) return false;
          for (auto stride : view.getMixedStrides()) if (!isOne(stride)) return false;
          piece.views.push_back(user);
          if (!users(view, view.getMixedOffsets(), view.getMixedSizes())) return false;
        } else if (auto copy = dyn_cast<memref::CopyOp>(user)) {
          if (copy.getTarget() != value || piece.copy ||
              copy->getBlock() != piece.insert->getBlock() ||
              !copy->isBeforeInBlock(piece.extract)) return false;
          piece.copy = copy; piece.offsets = offsets; piece.sizes = sizes;
        } else return false;
      }
      return true;
    };
    SmallVector<OpFoldResult> zeros(rank, attr(0)), shape;
    for (int64_t n : piece.allocation.getType().getShape()) shape.push_back(attr(n));
    return users(piece.allocation, zeros, shape) && piece.copy;
  }

  LogicalResult matchAndRewrite(tensor::InsertSliceOp last,
                                PatternRewriter &rewriter) const override {
    // Match once, at the end of a complete assembly chain.
    for (Operation *user : last->getUsers())
      if (auto insert = dyn_cast<tensor::InsertSliceOp>(user);
          insert && insert.getDest() == last.getResult()) return failure();
    SmallVector<Piece> pieces;
    Value current = last.getResult();
    while (auto insert = current.getDefiningOp<tensor::InsertSliceOp>()) {
      if (pieces.size() == 8 || insert->getBlock() != last->getBlock()) return failure();
      if (insert != last && !insert->hasOneUse()) return failure();
      for (auto stride : insert.getMixedStrides()) if (!isOne(stride)) return failure();
      pieces.push_back({insert});
      current = insert.getDest();
    }
    auto empty = current.getDefiningOp<tensor::EmptyOp>();
    if (!empty || !empty->hasAttr("tts.composite_assembly") ||
        !empty->hasOneUse() || !empty.getType().hasStaticShape() ||
        empty->getBlock() != last->getBlock() || pieces.empty()) return failure();
    auto element = empty.getType().getElementType();
    for (Piece &piece : pieces) {
      if (!analyze(piece) || piece.allocation.getType().getElementType() != element ||
          !empty->isBeforeInBlock(piece.copy)) return failure();
      // Slice bounds must already dominate the original copy. Thus no
      // arithmetic or read has to be moved across another memory effect.
      auto available = [&](ArrayRef<OpFoldResult> values) {
        for (OpFoldResult ofr : values)
          if (auto value = dyn_cast<Value>(ofr))
            if (auto *def = value.getDefiningOp(); def && def->getBlock() == last->getBlock() &&
                !def->isBeforeInBlock(piece.copy)) return false;
        return true;
      };
      if (!available(piece.extract.getMixedOffsets()) || !available(piece.extract.getMixedSizes()) ||
          !available(piece.insert.getMixedOffsets())) return failure();
    }
    Operation *previousCopy = nullptr;
    for (Piece &piece : llvm::reverse(pieces)) {
      if (previousCopy && !previousCopy->isBeforeInBlock(piece.copy)) return failure();
      previousCopy = piece.copy;
    }
    // All proofs above are read-only. Commit only after the complete chain has
    // been accepted, so a failed match leaves the original load path intact.
    rewriter.setInsertionPoint(empty);
    Value destination = rewriter.create<memref::AllocOp>(
        empty.getLoc(), MemRefType::get(empty.getType().getShape(), element));
    for (Piece &piece : llvm::reverse(pieces)) {
      rewriter.setInsertionPoint(piece.copy);
      Location loc = piece.copy.getLoc();
      auto idx = [&](OpFoldResult v) { return getValueOrCreateConstantIndexOp(rewriter, loc, v); };
      auto c = [&](int64_t n) -> Value { return rewriter.create<arith::ConstantIndexOp>(loc, n); };
      auto add = [&](Value a, Value b) -> Value { return rewriter.createOrFold<arith::AddIOp>(loc, a, b); };
      auto sub = [&](Value a, Value b) -> Value { return rewriter.createOrFold<arith::SubIOp>(loc, a, b); };
      auto min = [&](Value a, Value b) -> Value { return rewriter.createOrFold<arith::MinSIOp>(loc, a, b); };
      auto max = [&](Value a, Value b) -> Value { return rewriter.createOrFold<arith::MaxSIOp>(loc, a, b); };
      SmallVector<OpFoldResult> srcOffsets, sizes, dstOffsets, dstSizes;
      auto extractedOffsets = piece.extract.getMixedOffsets();
      auto extractedSizes = piece.extract.getMixedSizes();
      SmallVector<Value> relative;
      for (unsigned axis = 0; axis < piece.offsets.size(); ++axis) {
        Value begin = idx(piece.offsets[axis]), extent = idx(piece.sizes[axis]);
        Value consumedBegin = idx(extractedOffsets[axis]), consumedSize = idx(extractedSizes[axis]);
        // Clamp even empty intersections inside both views. A zero-sized
        // subview must not start beyond its source's dynamic extent.
        Value start = min(max(sub(consumedBegin, begin), c(0)), extent);
        Value end = min(extent, max(c(0), sub(add(consumedBegin, consumedSize), begin)));
        Value size = max(c(0), sub(end, start));
        srcOffsets.push_back(getAsOpFoldResult(start)); sizes.push_back(getAsOpFoldResult(size));
        relative.push_back(min(consumedSize, max(c(0), sub(add(begin, start), consumedBegin))));
      }
      auto dropped = piece.insert.getDroppedDims();
      auto insertedOffsets = piece.insert.getMixedOffsets();
      unsigned sourceAxis = 0;
      for (unsigned axis = 0; axis < insertedOffsets.size(); ++axis) {
        if (dropped.test(axis)) {
          dstOffsets.push_back(insertedOffsets[axis]); dstSizes.push_back(rewriter.getIndexAttr(1));
        } else {
          dstOffsets.push_back(getAsOpFoldResult(add(idx(insertedOffsets[axis]), relative[sourceAxis])));
          dstSizes.push_back(sizes[sourceAxis++]);
        }
      }
      SmallVector<OpFoldResult> srcStrides(sizes.size(), rewriter.getIndexAttr(1));
      SmallVector<OpFoldResult> dstStrides(dstSizes.size(), rewriter.getIndexAttr(1));
      Value source = rewriter.create<memref::SubViewOp>(loc, piece.copy.getSource(), srcOffsets, sizes, srcStrides);
      SmallVector<int64_t> shape;
      for (OpFoldResult size : sizes) shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
      auto dstType = cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
          shape, cast<MemRefType>(destination.getType()), dstOffsets, dstSizes, dstStrides));
      Value target = rewriter.create<memref::SubViewOp>(loc, dstType, destination, dstOffsets, dstSizes, dstStrides);
      auto copy = rewriter.create<memref::CopyOp>(loc, source, target);
      copy->setAttrs(piece.copy->getAttrs());
      rewriter.eraseOp(piece.copy);
    }
    rewriter.setInsertionPoint(last);
    Value result = rewriter.create<bufferization::ToTensorOp>(last.getLoc(), empty.getType(), destination, true, true);
    rewriter.replaceOp(last, result);
    // Reverse traversal order follows tensor uses from the final result to
    // the initial empty tensor. Remove only operations proved private above.
    for (Piece &piece : pieces) {
      if (piece.insert != last) rewriter.eraseOp(piece.insert);
      rewriter.eraseOp(piece.extract);
      rewriter.eraseOp(piece.tensor);
      for (Operation *view : llvm::reverse(piece.views)) rewriter.eraseOp(view);
      rewriter.eraseOp(piece.allocation);
    }
    rewriter.eraseOp(empty);
    return success();
  }
};
} // namespace

#include "CompositeBroadcastAssembly.inc"

void populateCompositeAssemblyPatterns(RewritePatternSet &patterns) {
  patterns.add<CompositeAssembly, CompositeBroadcastAssembly,
               CompositeIdentityAssembly, CompositeSinkFallbackFill>(
      patterns.getContext());
}
