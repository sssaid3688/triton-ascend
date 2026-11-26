// Project a conjunction of logical intervals onto the pointer's existing
// decomposition. A repeated axis contributes at most two residue intervals.
// Their Cartesian product is bounded before emitting any memory operation.
LogicalResult intervalSharedMaskLoad(triton::LoadOp op, PatternRewriter &b,
                                     bool optimize) {
  if (!op.getMask())
    return failure();
  auto original = cast<RankedTensorType>(op.getType());
  MemOpConverter::MemOpTransformer tf(
      MemOpConverter::MemOpTransformer::MemType::load, optimize);
  Value ptr = tf.createNewPtr(op.getPtr(), op.getLoc(), b);
  auto &ps = tf.ptrState;
  if (!ptr || !ps.shouldLinearize || ps.isPermuted || ps.stateInfo.size() > 6)
    return failure();
  SmallVector<int64_t> shape, originalShape(original.getShape());
  SmallVector<unsigned> groupSize;
  size_t cursor = 0;
  bool compressed = false;
  for (unsigned axis = 0; axis < original.getRank(); ++axis) {
    int64_t product = 1;
    unsigned count = 0;
    int64_t last = 0;
    while (cursor < ps.stateInfo.size() &&
           ps.stateInfo[cursor].dimIndex == axis) {
      auto &info = ps.stateInfo[cursor++];
      auto extent = getIntAttr(info.shape);
      if (!extent || *extent <= 0 || product > INT32_MAX / *extent)
        return failure();
      if (count && !isZero(ps.stateInfo[cursor - 2].stride))
        return failure();
      product *= *extent;
      last = *extent;
      ++count;
    }
    if (!count || product != originalShape[axis] ||
        isZero(ps.stateInfo[cursor - 1].stride))
      return failure();
    shape.push_back(last);
    groupSize.push_back(count);
    compressed |= count > 1;
  }
  if (!compressed || cursor != ps.stateInfo.size())
    return failure();
  Location loc = op.getLoc();
  auto c = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto min = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::MinSIOp>(loc, x, y);
  };
  auto max = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::MaxSIOp>(loc, x, y);
  };
  auto add = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::AddIOp>(loc, x, y);
  };
  auto sub = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::SubIOp>(loc, x, y);
  };
  auto idx = [&](OpFoldResult x) -> Value {
    if (auto n = getIntAttr(x))
      return c(*n);
    Value v = cast<Value>(x);
    return v.getType().isIndex()
               ? v
               : b.create<arith::IndexCastOp>(loc, b.getIndexType(), v)
                     .getResult();
  };
  SmallVector<Value> lo, hi;
  for (int64_t size : originalShape) {
    lo.push_back(c(0));
    hi.push_back(c(size));
  }
  unsigned nodes = 0;
  std::function<bool(Value, SmallVector<Operation *>)> mask =
      [&](Value v, SmallVector<Operation *> views) -> bool {
    if (++nodes > 256)
      return false;
    if (auto n = integer(v)) {
      if (!*n)
        hi[0] = c(0);
      return true;
    }
    if (auto a = v.getDefiningOp<arith::AndIOp>())
      return mask(a.getLhs(), views) && mask(a.getRhs(), views);
    auto *def = v.getDefiningOp();
    if (isa_and_nonnull<triton::BroadcastOp, triton::ExpandDimsOp,
                        triton::TransOp>(def)) {
      views.push_back(def);
      return mask(def->getOperand(0), views);
    }
    if (!isa_and_nonnull<arith::CmpIOp>(def))
      return false;
    for (Operation *view : llvm::reverse(views)) {
      IRMapping mapping;
      mapping.map(view->getOperand(0), v);
      v = b.clone(*view, mapping)->getResult(0);
    }
    MaskState state;
    if (failed(state.parse(v, loc, b)))
      return false;
    if (state.stateInfo.size() != originalShape.size())
      return false;
    for (unsigned axis = 0; axis < originalShape.size(); ++axis) {
      auto &info = state.stateInfo[axis];
      if (info.hasBroadCast)
        continue;
      if (getIntAttr(info.shape) != originalShape[axis] || !info.offset ||
          !info.rhs)
        return false;
      if (info.currentType != dimInfo::CompareType::slt &&
          info.currentType != dimInfo::CompareType::sge)
        return false;
      Value origin = idx(info.offset), bound = idx(info.rhs);
      Value before = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                             bound, origin);
      Value after =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, bound,
                                  add(origin, c(originalShape[axis] - 1)));
      Value distance = b.create<arith::SelectOp>(
          loc, after, c(originalShape[axis]), sub(bound, origin));
      distance = b.create<arith::SelectOp>(loc, before, c(0), distance);
      if (info.currentType == dimInfo::CompareType::slt)
        hi[axis] = min(hi[axis], distance);
      else
        lo[axis] = max(lo[axis], distance);
    }
    return true;
  };
  if (!mask(op.getMask(), {}))
    return failure();
  struct Interval {
    Value lo, hi;
  };
  SmallVector<SmallVector<Interval>> intervals;
  unsigned leaves = 1;
  for (unsigned axis = 0; axis < shape.size(); ++axis) {
    hi[axis] = max(lo[axis], hi[axis]);
    if (groupSize[axis] == 1) {
      intervals.push_back({{lo[axis], hi[axis]}});
      continue;
    }
    Value width = sub(hi[axis], lo[axis]), period = c(shape[axis]);
    Value covers = b.createOrFold<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                                 width, period);
    Value phase = b.createOrFold<arith::RemSIOp>(loc, lo[axis], period);
    Value first = b.createOrFold<arith::SelectOp>(loc, covers, c(0), phase);
    Value last = b.createOrFold<arith::SelectOp>(
        loc, covers, period, min(period, add(phase, width)));
    Value wrap = b.createOrFold<arith::SelectOp>(
        loc, covers, c(0), max(c(0), sub(add(phase, width), period)));
    SmallVector<Interval> pieces{{first, last}};
    auto wrapValue = getConstantIntValue(wrap);
    if (!wrapValue || *wrapValue != 0)
      pieces.push_back({c(0), wrap});
    leaves *= pieces.size();
    if (leaves > 8)
      return failure();
    intervals.push_back(pieces);
  }
  auto tensorType = RankedTensorType::get(shape, original.getElementType());
  Value result;
  for (unsigned leaf = 0; leaf < leaves; ++leaf) {
    unsigned index = leaf;
    Value leafMask;
    for (unsigned axis = 0; axis < shape.size(); ++axis) {
      auto interval = intervals[axis][index % intervals[axis].size()];
      index /= intervals[axis].size();
      Value r = b.create<triton::MakeRangeOp>(
          loc, RankedTensorType::get({shape[axis]}, b.getI32Type()), 0,
          shape[axis]);
      auto splat = [&](Value value) -> Value {
        value = b.create<arith::IndexCastOp>(loc, b.getI32Type(), value);
        return b.create<triton::SplatOp>(loc, r.getType(), value);
      };
      Value lower = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, r,
                                            splat(interval.lo));
      Value upper = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, r,
                                            splat(interval.hi));
      Value m = b.create<arith::AndIOp>(loc, lower, upper);
      for (unsigned j = 0; j < shape.size(); ++j)
        if (j != axis)
          m = b.create<triton::ExpandDimsOp>(loc, m, j);
      m = b.create<triton::BroadcastOp>(
          loc, RankedTensorType::get(shape, b.getI1Type()), m);
      leafMask =
          leafMask ? b.create<arith::AndIOp>(loc, leafMask, m).getResult() : m;
    }
    auto read = b.create<triton::LoadOp>(loc, ptr, leafMask, Value(),
                                         op.getCache(), op.getEvict(), false);
    read->setAttr("tts.composite", b.getUnitAttr());
    result = result ? b.create<arith::SelectOp>(loc, leafMask, read.getResult(),
                                                result)
                          .getResult()
                    : read.getResult();
  }
  SmallVector<int64_t> expanded;
  for (auto [axis, info] : llvm::enumerate(ps.stateInfo)) {
    expanded.push_back(*getIntAttr(info.shape));
    if (isZero(info.stride))
      result = b.create<triton::ExpandDimsOp>(loc, result, axis);
  }
  result = b.create<triton::BroadcastOp>(
      loc, RankedTensorType::get(expanded, original.getElementType()), result);
  result = tf.materializeImplicitReshape(result, loc, b);
  if (op.getOther())
    result =
        b.create<arith::SelectOp>(loc, op.getMask(), result, op.getOther());
  b.replaceOp(op, result);
  return success();
}
