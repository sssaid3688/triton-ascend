// Bounded mixed-radix rectangles. Included in the private implementation only.
// No tensor div/rem is emitted: each run has constant higher digits, affine
// middle digits and a contiguous innermost digit.
bool subTransferBlockSaturation(int64_t lower, int64_t upper, Type element) {
  if (lower >= upper || !isa<IntegerType, FloatType>(element))
    return false;
  // The interval is in final addresses, not in logical-lane coordinates.
  // Use wide arithmetic even when the unbounded endpoint is INT64_MIN/MAX.
  unsigned elementBytes = (element.getIntOrFloatBitWidth() + 7) / 8;
  __int128 addressBytes = ((__int128)upper - lower + 1) * elementBytes;
  constexpr int64_t transferBlockBytes = 32;
  return addressBytes < transferBlockBytes;
}

struct RadixPlan {
  using Key =
      std::pair<int64_t, int64_t>; // floor(x / first) % second; 0 = no rem
  std::map<Key, int64_t> terms;
  Value coordinate, origin, source;
  int64_t constantOrigin = 0, bias = 0, block = 0, inner = 0, period = 0;
  int64_t maxLeaves = 0;
  SmallVector<int64_t> periods;
  unsigned nodes = 0, periodic = 0;
  bool bad = false;
  struct Bound {
    Value scalar;
    int64_t constant = 0;
    bool upper;
  };
  SmallVector<Bound> bounds;
  bool partialBounds = false;

  static bool accumulate(std::map<Key, int64_t> &map, Key key, int64_t value) {
    __int128 sum = (__int128)map[key] + value;
    if (sum < INT64_MIN || sum > INT64_MAX)
      return false;
    map[key] = (int64_t)sum;
    return true;
  }

  bool coordinateValue(Value v) {
    if (coordinate)
      return coordinate == v;
    bool lane = false;
    std::function<bool(Value, unsigned)> visit = [&](Value r,
                                                     unsigned depth) -> bool {
      if (depth > 16)
        return false;
      if (auto n = integer(r)) {
        __int128 sum = (__int128)constantOrigin + *n;
        if (sum < INT64_MIN || sum > INT64_MAX)
          return false;
        constantOrigin = (int64_t)sum;
        return true;
      }
      if (auto s = r.getDefiningOp<triton::SplatOp>()) {
        if (origin)
          return false;
        origin = s.getSrc();
        return true;
      }
      if (auto a = r.getDefiningOp<arith::AddIOp>())
        return visit(a.getLhs(), depth + 1) && visit(a.getRhs(), depth + 1);
      if (auto a = r.getDefiningOp<arith::ExtSIOp>())
        return visit(a.getIn(), depth + 1);
      auto range = r.getDefiningOp<triton::MakeRangeOp>();
      if (!range || lane || range.getStart() != 0 || range.getEnd() != block)
        return false;
      lane = true;
      return true;
    };
    if (!visit(v, 0) || !lane || constantOrigin < 0)
      return false;
    coordinate = v;
    return true;
  }
  bool atom(Value v, Key &key) {
    int64_t a = 1, d = 0;
    if (auto rem = v.getDefiningOp<arith::RemSIOp>()) {
      auto n = integer(rem.getRhs());
      if (!n || *n <= 0)
        return false;
      d = *n;
      v = rem.getLhs();
      ++periodic;
    }
    while (auto div = v.getDefiningOp<arith::DivSIOp>()) {
      auto n = integer(div.getRhs());
      if (!n || *n <= 0 || a > INT32_MAX / *n)
        return false;
      a *= *n;
      v = div.getLhs();
      ++periodic;
    }
    if (!coordinateValue(v))
      return false;
    key = {a, d};
    return true;
  }
  bool expression(Value v, int64_t coefficient = 1) {
    if (++nodes > 256)
      return false;
    if (auto n = integer(v)) {
      __int128 sum = (__int128)bias + (__int128)*n * coefficient;
      if (sum < INT64_MIN || sum > INT64_MAX)
        return false;
      bias = (int64_t)sum;
      return true;
    }
    // Test the shared coordinate before descending through its affine origin.
    if (coordinate && coordinate == v)
      return accumulate(terms, {1, 0}, coefficient);
    if (auto a = v.getDefiningOp<arith::MulIOp>()) {
      auto n = integer(a.getRhs());
      Value x = a.getLhs();
      if (!n) {
        n = integer(a.getLhs());
        x = a.getRhs();
      }
      if (!n)
        return false;
      __int128 product = (__int128)coefficient * *n;
      return product >= INT64_MIN && product <= INT64_MAX &&
             expression(x, (int64_t)product);
    }
    if (auto a = v.getDefiningOp<arith::AddIOp>()) {
      // A coordinate may itself be the entire offset, but such an access is
      // already covered by the original converter and is not a new candidate.
      return expression(a.getLhs(), coefficient) &&
             expression(a.getRhs(), coefficient);
    }
    if (auto a = v.getDefiningOp<arith::SubIOp>()) {
      if (coefficient == INT64_MIN)
        return false;
      return expression(a.getLhs(), coefficient) &&
             expression(a.getRhs(), -coefficient);
    }
    Key key;
    if (!atom(v, key))
      return false;
    return accumulate(terms, key, coefficient);
  }
  static bool multiple(Value v, int64_t factor, unsigned depth = 0) {
    if (factor == 1)
      return true;
    if (depth > 16)
      return false;
    if (auto n = integer(v))
      return *n % factor == 0;
    // Two's-complement wrap preserves a power-of-two congruence. Arbitrary
    // moduli require a proof of multiplication overflow and are not assumed.
    if (factor & (factor - 1))
      return false;
    if (auto s = v.getDefiningOp<triton::SplatOp>())
      return multiple(s.getSrc(), factor, depth + 1);
    if (auto a = v.getDefiningOp<arith::MulIOp>())
      return multiple(a.getLhs(), factor, depth + 1) ||
             multiple(a.getRhs(), factor, depth + 1);
    if (auto a = v.getDefiningOp<arith::AddIOp>())
      return multiple(a.getLhs(), factor, depth + 1) &&
             multiple(a.getRhs(), factor, depth + 1);
    if (auto a = v.getDefiningOp<arith::ExtSIOp>())
      return multiple(a.getIn(), factor, depth + 1);
    return false;
  }
  bool mask(Value v) {
    if (!v)
      return true;
    if (++nodes > 256)
      return false;
    if (auto n = integer(v)) {
      if (!*n)
        bounds.push_back({{}, 0, true});
      return true;
    }
    if (auto a = v.getDefiningOp<arith::AndIOp>())
      return mask(a.getLhs()) && mask(a.getRhs());
    auto cmp = v.getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getLhs() != coordinate)
      return false;
    bool upper = cmp.getPredicate() == arith::CmpIPredicate::slt;
    if (!upper && cmp.getPredicate() != arith::CmpIPredicate::sge)
      return false;
    if (auto n = integer(cmp.getRhs())) {
      partialBounds |= *n % inner != 0;
      bounds.push_back({{}, *n, upper});
      return true;
    }
    if (auto s = cmp.getRhs().getDefiningOp<triton::SplatOp>()) {
      partialBounds |= !multiple(s.getSrc(), inner);
      bounds.push_back({s.getSrc(), 0, upper});
      return true;
    }
    return false;
  }
  bool plan(triton::LoadOp op) {
    auto t = dyn_cast<RankedTensorType>(op.getPtr().getType());
    if (!t || t.getRank() != 1)
      return false;
    block = t.getNumElements();
    auto add = op.getPtr().getDefiningOp<triton::AddPtrOp>();
    if (!add)
      return false;
    auto splat = add.getPtr().getDefiningOp<triton::SplatOp>();
    if (!splat || !isa<triton::PointerType>(splat.getSrc().getType()))
      return false;
    source = splat.getSrc();
    if (!expression(add.getOffset()) || periodic < 2 || !coordinate)
      return false;
    for (auto &[key, c] : terms) {
      if (!c)
        continue;
      if (key.first > 1)
        inner = std::gcd(inner, key.first);
      if (key.first == 1 && key.second)
        inner = std::gcd(inner, key.second);
    }
    if (inner < 1 || inner > block || block % inner ||
        (origin && !multiple(origin, inner)) || constantOrigin % inner != 0)
      return false;
    std::map<Key, int64_t> normalized;
    for (auto &[key, c] : terms) {
      if (inner > 1 && key.first == 1 && key.second > inner) {
        if (!accumulate(normalized, {1, inner}, c))
          return false;
        __int128 product = (__int128)c * inner;
        if (product < INT64_MIN || product > INT64_MAX)
          return false;
        if (!accumulate(normalized, {inner, key.second / inner},
                        (int64_t)product))
          return false;
      } else if (!accumulate(normalized, key, c))
        return false;
    }
    terms = std::move(normalized);
    SmallVector<int64_t> boundaries;
    for (auto &[key, c] : terms) {
      if (!c)
        continue;
      auto [a, d] = key;
      if (d == 1)
        continue;
      if (a > inner)
        boundaries.push_back(a / inner);
      if (a >= inner && d && !(a == 1 && d == inner)) {
        if (a > INT64_MAX / d)
          return false;
        boundaries.push_back(a / inner * d);
      }
    }
    if (boundaries.empty())
      return false;
    llvm::sort(boundaries);
    for (int64_t boundary : boundaries)
      if (!llvm::any_of(periods, [&](int64_t x) { return boundary % x == 0; }))
        periods.push_back(boundary);
    period = periods.front();
    if (period <= 0)
      return false;
    int64_t rows = block / inner;
    maxLeaves = 1;
    for (int64_t p : periods) {
      // Overflow-free ceil((rows - 1) / p), including i64 periods near MAX.
      maxLeaves += (rows - 1) / p + ((rows - 1) % p != 0);
      if (maxLeaves > 7)
        return false;
    }
    return mask(op.getMask()) && maxLeaves + (partialBounds ? 2 : 0) <= 7;
  }
};

LogicalResult rectangularRadixLoad(triton::LoadOp op, PatternRewriter &b) {
  RadixPlan p;
  if (!p.plan(op))
    return failure();
  Location loc = op.getLoc();
  Type index = b.getIndexType();
  Type element = cast<RankedTensorType>(op.getType()).getElementType();
  Type integerType = elementType(p.coordinate);
  int64_t rows = p.block / p.inner, capacity = std::min(rows, p.period);
  int64_t leaves = p.maxLeaves;
  auto c = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto castIndex = [&](Value v) -> Value {
    return v.getType().isIndex()
               ? v
               : b.create<arith::IndexCastOp>(loc, index, v).getResult();
  };
  auto add = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::AddIOp>(loc, x, y);
  };
  auto sub = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::SubIOp>(loc, x, y);
  };
  auto mul = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::MulIOp>(loc, x, y);
  };
  auto div = [&](Value x, int64_t d) -> Value {
    return b.createOrFold<arith::DivSIOp>(loc, x, c(d));
  };
  auto rem = [&](Value x, int64_t d) -> Value {
    return b.createOrFold<arith::RemSIOp>(loc, x, c(d));
  };
  auto min = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::MinSIOp>(loc, x, y);
  };
  auto mixed = [&](Value v) -> OpFoldResult { return getAsOpFoldResult(v); };
  auto range = [&](int64_t n) -> Value {
    return b.create<triton::MakeRangeOp>(
        loc, RankedTensorType::get({n}, b.getI32Type()), 0, n);
  };
  SmallVector<int64_t> shape{capacity, p.inner};
  auto broadcastAxis = [&](Value v, unsigned axis) -> Value {
    Value e = b.create<triton::ExpandDimsOp>(loc, v, 1 - axis);
    return b.create<triton::BroadcastOp>(
        loc,
        RankedTensorType::get(shape,
                              cast<ShapedType>(v.getType()).getElementType()),
        e);
  };
  auto vectorIndex = [&](Value v, int64_t n) -> Value {
    Value intValue = b.create<arith::IndexCastOp>(loc, integerType, v);
    return b.create<triton::SplatOp>(
        loc, RankedTensorType::get({n}, integerType), intValue);
  };
  auto integerRange = [&](int64_t n) -> Value {
    Value v = range(n);
    if (integerType.isInteger(64))
      v = b.create<arith::ExtSIOp>(loc, RankedTensorType::get({n}, integerType),
                                   v);
    return v;
  };
  int64_t rowStride = 0, colStride = 0;
  for (auto &[key, coefficient] : p.terms) {
    if (key.second == 1)
      continue;
    __int128 r = rowStride, co = colStride;
    if (p.inner == 1 && key.first == 1)
      r += coefficient;
    else if (key.first == 1) {
      co += coefficient;
      if (!key.second)
        r += (__int128)coefficient * p.inner;
    } else if (key.first == p.inner)
      r += coefficient;
    if (r < INT32_MIN || r > INT32_MAX || co < INT32_MIN || co > INT32_MAX)
      return failure();
    rowStride = (int64_t)r;
    colStride = (int64_t)co;
  }
  // Keep duplicate-address compaction in the existing guarded load lowering.
  if (!rowStride || (!colStride && p.inner != 1))
    return failure();
  // Splitting a noncontiguous load into several stride-template calls also
  // introduces fixed-shape padding and result assembly. Without a contiguous
  // axis there is no batch transfer to amortize that work. Keep a single
  // affine rectangle, but reject a multi-rectangle SIMT-only candidate.
  int64_t costLeaves = leaves + (p.partialBounds ? 2 : 0);
  bool contiguous = false, strided = false;
  auto considerCostAxis = [&](int64_t extent, int64_t stride) {
    contiguous |= extent > 1 && stride == 1;
    strided |= extent > 1 && stride != 0 && stride != 1;
  };
  if (!p.origin && llvm::none_of(p.bounds, [](auto bound) {
        return bool(bound.scalar);
      })) {
    int64_t lo = 0, hi = p.block;
    for (auto bound : p.bounds) {
      __int128 delta = (__int128)bound.constant - p.constantOrigin;
      int64_t limit =
          (int64_t)std::max<__int128>(0, std::min<__int128>(p.block, delta));
      if (bound.upper)
        hi = std::min(hi, limit);
      else
        lo = std::max(lo, limit);
    }
    hi = std::max(lo, hi);
    // Overflow-free ceil(lo / inner), with 0 <= lo <= block.
    int64_t firstFull = lo / p.inner + (lo % p.inner != 0);
    int64_t lastFull = hi / p.inner;
    int64_t cursor = 0;
    costLeaves = 0;
    while (cursor < rows) {
      int64_t count = rows - cursor;
      for (int64_t period : p.periods) {
        __int128 start = (__int128)p.constantOrigin / p.inner + cursor;
        count = std::min(count, period - (int64_t)(start % period));
      }
      int64_t active =
          std::max<int64_t>(0, std::min(cursor + count, lastFull) -
                                   std::max(cursor, firstFull));
      if (active) {
        ++costLeaves;
        considerCostAxis(active, rowStride);
        considerCostAxis(p.inner, colStride);
      }
      cursor += count;
    }
    if (p.partialBounds && hi > lo) {
      int64_t firstRow = lo / p.inner, lastRow = hi / p.inner;
      int64_t firstCol = lo % p.inner, lastCol = hi % p.inner;
      int64_t head = firstCol ?
          (firstRow != lastRow ? p.inner : lastCol) - firstCol : 0;
      int64_t tail = firstRow != lastRow || !firstCol ? lastCol : 0;
      for (int64_t count : {head, tail})
        if (count > 0) {
          ++costLeaves;
          considerCostAxis(count, colStride);
        }
    }
  } else {
    considerCostAxis(capacity, rowStride);
    considerCostAxis(p.inner, colStride);
  }
  if (costLeaves > 1 && strided && !contiguous)
    return b.notifyMatchFailure(
        op, "cost: multiple strided fragments without a contiguous transfer axis");
  Value origin = p.origin ? add(castIndex(p.origin), c(p.constantOrigin))
                          : c(p.constantOrigin);
  Value rowOrigin = div(origin, p.inner), cursor = c(0);
  auto max = [&](Value x, Value y) -> Value {
    return b.createOrFold<arith::MaxSIOp>(loc, x, y);
  };
  auto distance = [&](Value limit) -> Value {
    Value before =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, limit, origin);
    Value after = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, limit,
                                          add(origin, c(p.block - 1)));
    Value delta =
        b.create<arith::SelectOp>(loc, after, c(p.block), sub(limit, origin));
    return b.create<arith::SelectOp>(loc, before, c(0), delta);
  };
  Value validLo = c(0), validHi = c(p.block);
  for (auto &bound : p.bounds) {
    Value boundValue =
        bound.scalar ? castIndex(bound.scalar) : c(bound.constant);
    Value limit = distance(boundValue);
    if (bound.upper)
      validHi = min(validHi, limit);
    else
      validLo = max(validLo, limit);
  }
  validHi = max(validLo, validHi);
  Value firstFull =
      b.createOrFold<arith::CeilDivSIOp>(loc, validLo, c(p.inner));
  Value lastFull = div(validHi, p.inner);
  auto addressAt = [&](Value x) -> Value {
    Value base = c(p.bias);
    for (auto &[key, coefficient] : p.terms) {
      if (!coefficient || key.second == 1)
        continue;
      Value digit = div(x, key.first);
      if (key.second)
        digit = rem(digit, key.second);
      base = add(base, mul(digit, c(coefficient)));
    }
    return base;
  };
  Value dest =
      b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{rows, p.inner}, element);
  dest.getDefiningOp()->setAttr("tts.composite_assembly", b.getUnitAttr());
  Value rr = integerRange(capacity), cc = integerRange(p.inner);
  Value rowOffset =
      b.create<arith::MulIOp>(loc, rr, vectorIndex(c(rowStride), capacity));
  Value colOffset =
      b.create<arith::MulIOp>(loc, cc, vectorIndex(c(colStride), p.inner));
  Value offsets = b.create<arith::AddIOp>(loc, broadcastAxis(rowOffset, 0),
                                          broadcastAxis(colOffset, 1));
  for (int64_t leaf = 0; leaf < leaves; ++leaf) {
    Value remaining = sub(c(rows), cursor);
    Value nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                             remaining, c(0));
    Value start = b.create<arith::SelectOp>(loc, nonempty,
                                            add(rowOrigin, cursor), rowOrigin);
    Value count = remaining;
    for (int64_t period : p.periods)
      count = min(count, sub(c(period), rem(start, period)));
    Value x = mul(start, c(p.inner)), base = addressAt(x);
    Value baseScalar = b.create<arith::IndexCastOp>(loc, integerType, base);
    Value baseTensor = b.create<triton::SplatOp>(
        loc, RankedTensorType::get(shape, integerType), baseScalar);
    Value fullOffset = b.create<arith::AddIOp>(loc, offsets, baseTensor);
    Value ptr = b.create<triton::SplatOp>(
        loc, RankedTensorType::get(shape, p.source.getType()), p.source);
    ptr = b.create<triton::AddPtrOp>(loc, ptr.getType(), ptr, fullOffset);
    Value mask = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, rr,
                                         vectorIndex(count, capacity));
    for (auto bound :
         {std::pair<Value, bool>{firstFull, false}, {lastFull, true}}) {
      Value limit = min(max(sub(bound.first, cursor), c(0)), count);
      Value cmp = b.create<arith::CmpIOp>(
          loc,
          bound.second ? arith::CmpIPredicate::slt : arith::CmpIPredicate::sge,
          rr, vectorIndex(limit, capacity));
      mask = b.create<arith::AndIOp>(loc, mask, cmp);
    }
    mask = broadcastAxis(mask, 0);
    auto read = b.create<triton::LoadOp>(loc, ptr, mask, Value(), op.getCache(),
                                         op.getEvict(), false);
    read->setAttr("tts.composite", b.getUnitAttr());
    SmallVector<OpFoldResult> sizes{mixed(count), b.getIndexAttr(p.inner)};
    SmallVector<OpFoldResult> zeros{b.getIndexAttr(0), b.getIndexAttr(0)};
    SmallVector<OpFoldResult> strides{b.getIndexAttr(1), b.getIndexAttr(1)};
    Value slice =
        b.create<tensor::ExtractSliceOp>(loc, read, zeros, sizes, strides);
    dest = b.create<tensor::InsertSliceOp>(
        loc, slice, dest,
        SmallVector<OpFoldResult>{mixed(cursor), b.getIndexAttr(0)}, sizes,
        strides);
    cursor = add(cursor, count);
  }
  if (p.partialBounds) {
    Value firstRow = div(validLo, p.inner), lastRow = div(validHi, p.inner);
    Value firstCol = rem(validLo, p.inner), lastCol = rem(validHi, p.inner);
    Value different = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                              firstRow, lastRow);
    Value hasHead =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, firstCol, c(0));
    Value headEnd =
        b.create<arith::SelectOp>(loc, different, c(p.inner), lastCol);
    Value headCount = b.create<arith::SelectOp>(
        loc, hasHead, max(sub(headEnd, firstCol), c(0)), c(0));
    Value noHead =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, firstCol, c(0));
    Value tailAllowed = b.create<arith::OrIOp>(loc, different, noHead);
    Value tailCount =
        b.create<arith::SelectOp>(loc, tailAllowed, lastCol, c(0));
    auto edge = [&](Value row, Value column, Value count) {
      Value safeRow = min(row, c(rows - 1));
      Value base = addressAt(add(origin, mul(safeRow, c(p.inner))));
      Value off =
          b.create<arith::AddIOp>(loc, colOffset, vectorIndex(base, p.inner));
      Value ptr = b.create<triton::SplatOp>(
          loc, RankedTensorType::get({p.inner}, p.source.getType()), p.source);
      ptr = b.create<triton::AddPtrOp>(loc, ptr.getType(), ptr, off);
      Value lower = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, cc,
                                            vectorIndex(column, p.inner));
      Value upper =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, cc,
                                  vectorIndex(add(column, count), p.inner));
      Value mask = b.create<arith::AndIOp>(loc, lower, upper);
      auto read = b.create<triton::LoadOp>(loc, ptr, mask, Value(),
                                           op.getCache(), op.getEvict(), false);
      read->setAttr("tts.composite", b.getUnitAttr());
      Value part = b.create<tensor::ExtractSliceOp>(
          loc, read, SmallVector<OpFoldResult>{mixed(column)},
          SmallVector<OpFoldResult>{mixed(count)},
          SmallVector<OpFoldResult>{b.getIndexAttr(1)});
      dest = b.create<tensor::InsertSliceOp>(
          loc, part, dest,
          SmallVector<OpFoldResult>{mixed(safeRow), mixed(column)},
          SmallVector<OpFoldResult>{b.getIndexAttr(1), mixed(count)},
          SmallVector<OpFoldResult>{b.getIndexAttr(1), b.getIndexAttr(1)});
    };
    edge(firstRow, firstCol, headCount);
    edge(lastRow, c(0), tailCount);
  }
  Value result = b.create<tensor::CollapseShapeOp>(
      loc, dest, ArrayRef<ReassociationIndices>{{0, 1}});
  if (op.getMask() && op.getOther())
    result =
        b.create<arith::SelectOp>(loc, op.getMask(), result, op.getOther());
  b.replaceOp(op, result);
  return success();
}

// General nested-radix interval cover. Each digit (x/a)%d contributes
// floor(x/a)-d*floor(x/(a*d)); a divisibility chain then gives affine digits
// in arbitrarily many rectangular axes, including repeated (zero stride) axes.
// This fallback retains the established rectangular fast path above verbatim.
LogicalResult hierarchicalRadixLoad(triton::LoadOp op, PatternRewriter &b) {
  auto tensor = dyn_cast<RankedTensorType>(op.getPtr().getType());
  auto ap = op.getPtr().getDefiningOp<triton::AddPtrOp>();
  auto splat = ap ? ap.getPtr().getDefiningOp<triton::SplatOp>()
                  : triton::SplatOp();
  if (!tensor || tensor.getRank() != 1 || !splat ||
      !isa<triton::PointerType>(splat.getSrc().getType()))
    return failure();
  RadixPlan p;
  p.block = tensor.getNumElements();
  p.inner = 1;
  p.source = splat.getSrc();
  Value expression = ap.getOffset();
  bool hasClamp = false;
  int64_t clampLower = INT64_MIN, clampUpper = INT64_MAX;
  for (unsigned depth = 0; depth < 16; ++depth) {
    Operation *def = expression.getDefiningOp();
    if (!isa_and_nonnull<arith::MinSIOp, arith::MaxSIOp>(def))
      break;
    auto n = integer(def->getOperand(1));
    Value next = def->getOperand(0);
    if (!n) { n = integer(def->getOperand(0)); next = def->getOperand(1); }
    if (!n)
      return failure();
    if (isa<arith::MinSIOp>(def)) clampUpper = std::min(clampUpper, *n);
    else clampLower = std::max(clampLower, *n);
    hasClamp = true;
    expression = next;
  }
  if (clampLower > clampUpper || !p.expression(expression) ||
      !p.periodic || !p.coordinate ||
      !p.mask(op.getMask()))
    return failure();
  // A guard evaluates address interval bounds in index width. Prove every
  // partial sum can be represented first; address-wrap cases retain the
  // original clamped path instead of using a wrapped interval as evidence.
  if (hasClamp) {
    __int128 lower = p.bias, upper = p.bias;
    int64_t coordinateMax = full(p.coordinate).hi;
    for (auto [key, coefficient] : p.terms) {
      int64_t extent = coordinateMax / key.first;
      if (key.second) extent = std::min(extent, key.second - 1);
      __int128 delta = (__int128)coefficient * extent;
      if (delta < 0) lower += delta; else upper += delta;
      if (lower < INT64_MIN || upper > INT64_MAX)
        return failure();
    }
  }

  std::map<int64_t, int64_t> floors;
  auto accumulate = [&](int64_t divisor, __int128 coefficient) {
    __int128 sum = (__int128)floors[divisor] + coefficient;
    if (sum < INT64_MIN || sum > INT64_MAX)
      return false;
    floors[divisor] = (int64_t)sum;
    return true;
  };
  for (auto &[key, coefficient] : p.terms) {
    auto [a, d] = key;
    if (!coefficient || d == 1)
      continue;
    if (!accumulate(a, coefficient))
      return failure();
    if (d && (a > INT64_MAX / d ||
              !accumulate(a * d, -(__int128)coefficient * d)))
      return failure();
  }
  SmallVector<int64_t> bases{1};
  for (auto [divisor, coefficient] : floors)
    if (coefficient && divisor > 1) {
      if (divisor % bases.back())
        return failure();
      bases.push_back(divisor);
    }
  if (bases.size() == 1)
    return failure();
  SmallVector<int64_t> weights;
  for (int64_t base : bases) {
    __int128 stride = 0;
    for (auto [divisor, coefficient] : floors)
      if (divisor <= base) {
        __int128 term = (__int128)coefficient * (base / divisor), sum;
        if (__builtin_add_overflow(stride, term, &sum))
          return failure();
        stride = sum;
      }
    // Downstream conversion cannot safely handle all negative-stride
    // hierarchical views yet. Preserve the original access in that domain.
    if (stride < 0 || stride > INT32_MAX)
      return failure();
    weights.push_back((int64_t)stride);
  }
  auto alignedEndpoint = [&](int64_t divisor) {
    if (p.block % divisor || p.constantOrigin % divisor ||
        (p.origin && !RadixPlan::multiple(p.origin, divisor)))
      return false;
    for (auto bound : p.bounds)
      if (bound.scalar ? !RadixPlan::multiple(bound.scalar, divisor)
                       : bound.constant % divisor != 0)
        return false;
    return true;
  };
  struct Piece { unsigned level; int64_t capacity; bool head; };
  SmallVector<Piece> pieces;
  auto append = [&](unsigned level, bool head, bool top) {
    int64_t capacity = p.block / bases[level];
    if (!top) {
      int64_t upper = bases[level + 1];
      if (alignedEndpoint(upper))
        return;
      capacity = std::min(capacity, upper / bases[level] - 1);
    }
    if (capacity > 0)
      pieces.push_back({level, capacity, head});
  };
  for (unsigned level = 0; level + 1 < bases.size(); ++level)
    append(level, true, false);
  append(bases.size() - 1, false, true);
  for (unsigned level = bases.size() - 1; level-- > 0;)
    append(level, false, false);
  if (pieces.empty() || pieces.size() > (hasClamp ? 6 : 7))
    return failure();
  for (auto piece : pieces)
    if (piece.level >= 6)
      return failure();

  // Cost depends on the rectangular access topology, not on a divisor or a
  // model name. Repeated (zero-stride) dimensions are not contiguous transfer
  // dimensions. Multiple noncontiguous template calls can be much slower than
  // the original indirect load, even though all tensor div/rem disappeared.
  // Pure scalar compaction and plans with a contiguous body remain eligible.
  std::optional<int64_t> staticCursor;
  int64_t staticHi = p.block;
  if (!p.origin && llvm::none_of(p.bounds, [](auto bound) {
        return bool(bound.scalar);
      })) {
    int64_t staticLo = 0;
    for (auto bound : p.bounds) {
      __int128 delta = (__int128)bound.constant - p.constantOrigin;
      int64_t limit =
          (int64_t)std::max<__int128>(0, std::min<__int128>(p.block, delta));
      if (bound.upper)
        staticHi = std::min(staticHi, limit);
      else
        staticLo = std::max(staticLo, limit);
    }
    staticHi = std::max(staticLo, staticHi);
    staticCursor = staticLo;
  }
  unsigned costPieces = 0;
  bool contiguous = false, strided = false;
  auto considerAxis = [&](int64_t extent, int64_t stride) {
    contiguous |= extent > 1 && stride == 1;
    strided |= extent > 1 && stride != 0 && stride != 1;
  };
  for (auto piece : pieces) {
    int64_t extent = piece.capacity;
    if (staticCursor) {
      int64_t base = bases[piece.level];
      extent = (staticHi - *staticCursor) / base;
      if (piece.head) {
        int64_t ratio = bases[piece.level + 1] / base;
        __int128 start = (__int128)p.constantOrigin + *staticCursor;
        int64_t phase = (int64_t)((start / base) % ratio);
        extent = std::min(extent, phase ? ratio - phase : 0);
      }
      *staticCursor += extent * base;
    }
    if (!extent)
      continue;
    ++costPieces;
    considerAxis(extent, weights[piece.level]);
    for (unsigned j = piece.level; j-- > 0;)
      considerAxis(bases[j + 1] / bases[j], weights[j]);
  }
  if (costPieces > 1 && strided && !contiguous)
    return b.notifyMatchFailure(
        op, "cost: multiple strided fragments without a contiguous transfer axis");
  // Apply the shared clamp policy only after excluding statically empty
  // pieces. A single remaining rectangle does not pay multi-read assembly.
  if (costPieces > 1 && hasClamp && subTransferBlockSaturation(
                      clampLower, clampUpper,
                      cast<RankedTensorType>(op.getType()).getElementType()))
    return b.notifyMatchFailure(
        op, "cost: bounded saturation span is smaller than a transfer block");

  Block fallbackScratch;
  triton::LoadOp fallback;
  if (hasClamp) {
    PatternRewriter fallbackBuilder(b.getContext());
    fallbackBuilder.setInsertionPointToEnd(&fallbackScratch);
    IRMapping mapping;
    unsigned budget = 256;
    Value pointer = localMask(op.getPtr(), fallbackBuilder, mapping, budget);
    Value mask = localMask(op.getMask(), fallbackBuilder, mapping, budget);
    if (!pointer || (op.getMask() && !mask))
      return failure();
    fallback = cast<triton::LoadOp>(fallbackBuilder.clone(*op));
    fallback.getPtrMutable().assign(pointer);
    if (mask) fallback.getMaskMutable().assign(mask);
    fallback->setAttr("tts.composite_fallback", b.getUnitAttr());
  }

  Location loc = op.getLoc();
  Type it = elementType(p.coordinate);
  Type element = cast<RankedTensorType>(op.getType()).getElementType();
  auto c = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto index = [&](Value v) -> Value {
    return v.getType().isIndex() ? v :
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), v).getResult();
  };
  auto add = [&](Value x, Value y) -> Value { return b.createOrFold<arith::AddIOp>(loc, x, y); };
  auto sub = [&](Value x, Value y) -> Value { return b.createOrFold<arith::SubIOp>(loc, x, y); };
  auto mul = [&](Value x, Value y) -> Value { return b.createOrFold<arith::MulIOp>(loc, x, y); };
  auto div = [&](Value x, int64_t d) -> Value { return b.createOrFold<arith::DivSIOp>(loc, x, c(d)); };
  auto rem = [&](Value x, int64_t d) -> Value { return b.createOrFold<arith::RemSIOp>(loc, x, c(d)); };
  auto min = [&](Value x, Value y) -> Value { return b.createOrFold<arith::MinSIOp>(loc, x, y); };
  auto max = [&](Value x, Value y) -> Value { return b.createOrFold<arith::MaxSIOp>(loc, x, y); };
  auto mixed = [&](Value v) -> OpFoldResult { return getAsOpFoldResult(v); };
  Value origin = p.origin ? add(index(p.origin), c(p.constantOrigin)) : c(p.constantOrigin);
  auto distance = [&](Value bound) -> Value {
    Value before = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, bound, origin);
    Value after = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, bound, add(origin, c(p.block - 1)));
    Value n = b.create<arith::SelectOp>(loc, after, c(p.block), sub(bound, origin));
    return b.create<arith::SelectOp>(loc, before, c(0), n);
  };
  Value lo = c(0), hi = c(p.block);
  for (auto bound : p.bounds) {
    Value n = distance(bound.scalar ? index(bound.scalar) : c(bound.constant));
    if (bound.upper) hi = min(hi, n); else lo = max(lo, n);
  }
  hi = max(lo, hi);
  scf::IfOp clampGuard;
  if (hasClamp) {
    Value nonempty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, hi, lo);
    Value first = b.create<arith::SelectOp>(loc, nonempty, add(origin, lo), origin);
    Value last = b.create<arith::SelectOp>(loc, nonempty, add(origin, sub(hi, c(1))), origin);
    Value addressLo = c(p.bias), addressHi = c(p.bias);
    for (auto [key, coefficient] : p.terms) {
      if (!coefficient || key.second == 1) continue;
      Value lower = div(first, key.first), upper = div(last, key.first);
      if (key.second) {
        Value samePeriod = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
            div(lower, key.second), div(upper, key.second));
        lower = b.create<arith::SelectOp>(loc, samePeriod, rem(lower, key.second), c(0));
        upper = b.create<arith::SelectOp>(loc, samePeriod, rem(upper, key.second), c(key.second - 1));
      }
      if (coefficient < 0) std::swap(lower, upper);
      addressLo = add(addressLo, mul(lower, c(coefficient)));
      addressHi = add(addressHi, mul(upper, c(coefficient)));
    }
    auto width = full(expression);
    int64_t lower = std::max(clampLower, width.lo);
    int64_t upper = std::min(clampUpper, width.hi);
    Value lowSafe = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, addressLo, c(lower));
    Value highSafe = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, addressHi, c(upper));
    Value safe = b.create<arith::AndIOp>(loc, lowSafe, highSafe);
    Value empty = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, hi, lo);
    safe = b.create<arith::OrIOp>(loc, safe, empty);
    clampGuard = b.create<scf::IfOp>(loc, TypeRange{op.getType()}, safe, true);
    b.setInsertionPointToStart(clampGuard.thenBlock());
  }
  // Cursor is a logical offset, not an absolute endpoint. This avoids forming
  // origin+B (which is one past INT_MAX for a valid last tile).
  Value cursor = lo;
  Value result = b.create<tensor::EmptyOp>(loc, ArrayRef<int64_t>{p.block}, element);
  result.getDefiningOp()->setAttr("tts.composite_assembly", b.getUnitAttr());
  for (auto piece : pieces) {
    int64_t base = bases[piece.level];
    Value remaining = sub(hi, cursor), count = div(remaining, base);
    Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, remaining, c(0));
    Value start = b.create<arith::SelectOp>(loc, active, add(origin, cursor), origin);
    if (piece.head) {
      int64_t ratio = bases[piece.level + 1] / base;
      Value phase = rem(div(start, base), ratio);
      Value misaligned = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, phase, c(0));
      Value head = b.create<arith::SelectOp>(loc, misaligned, sub(c(ratio), phase), c(0));
      count = min(count, head);
    }
    Value size = mul(count, c(base));
    SmallVector<int64_t> shape{piece.capacity}, strides{weights[piece.level]};
    for (unsigned j = piece.level; j-- > 0;) {
      shape.push_back(bases[j + 1] / bases[j]);
      strides.push_back(weights[j]);
    }
    // Base arithmetic is performed in index width and cast once to the
    // original address width. All digit arithmetic is nonnegative; linear
    // coefficient arithmetic retains the original two's-complement wrapping.
    Value address = c(p.bias);
    for (auto [denominator, coefficient] : floors)
      if (coefficient)
        address = add(address, mul(div(start, denominator), c(coefficient)));
    Value scalarOffset = b.create<arith::IndexCastOp>(loc, it, address);
    SmallVector<int64_t> loadShape;
    SmallVector<unsigned> kept;
    for (unsigned axis = 0; axis < shape.size(); ++axis)
      if (strides[axis] && shape[axis] > 1) {
        loadShape.push_back(shape[axis]); kept.push_back(axis);
      }
    auto splatTo = [&](Value value, ArrayRef<int64_t> target) -> Value {
      return target.empty() ? value : b.create<triton::SplatOp>(loc, RankedTensorType::get(target, value.getType()), value).getResult();
    };
    auto broadcast = [&](Value value, unsigned axis) -> Value {
      for (unsigned j = 0; j < loadShape.size(); ++j)
        if (j != axis) value = b.create<triton::ExpandDimsOp>(loc, value, j);
      return b.create<triton::BroadcastOp>(loc, RankedTensorType::get(loadShape, it), value);
    };
    Value offset = splatTo(scalarOffset, loadShape);
    Value live = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, count, c(0));
    Value mask = splatTo(live, loadShape);
    for (auto [axis, original] : llvm::enumerate(kept)) {
      Value r = b.create<triton::MakeRangeOp>(loc, RankedTensorType::get({loadShape[axis]}, b.getI32Type()), 0, loadShape[axis]);
      if (it.isInteger(64)) r = b.create<arith::ExtSIOp>(loc, RankedTensorType::get({loadShape[axis]}, it), r);
      Value scale = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(it, strides[original]));
      Value scaled = b.create<arith::MulIOp>(loc, r, splatTo(scale, ArrayRef<int64_t>{loadShape[axis]}));
      offset = b.create<arith::AddIOp>(loc, offset, broadcast(scaled, axis));
      if (original == 0) {
        Value limit = b.create<arith::IndexCastOp>(loc, it, count);
        Value cmp = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, r, splatTo(limit, ArrayRef<int64_t>{loadShape[axis]}));
        for (unsigned j = 0; j < loadShape.size(); ++j)
          if (j != axis) cmp = b.create<triton::ExpandDimsOp>(loc, cmp, j);
        mask = b.create<triton::BroadcastOp>(loc, RankedTensorType::get(loadShape, b.getI1Type()), cmp);
      }
    }
    Value ptr = splatTo(p.source, loadShape);
    ptr = b.create<triton::AddPtrOp>(loc, ptr.getType(), ptr, offset);
    Value value;
    if (loadShape.empty()) {
      value = guardedCompositeScalarLoad(op, ptr, live, b);
    } else {
      auto read = b.create<triton::LoadOp>(loc, ptr, mask, Value(), op.getCache(), op.getEvict(), false);
      read->setAttr("tts.composite", b.getUnitAttr());
      value = read;
    }
    if (loadShape.empty()) value = splatTo(value, shape);
    else {
      for (unsigned axis = 0; axis < shape.size(); ++axis)
        if (!strides[axis] || shape[axis] == 1)
          value = b.create<triton::ExpandDimsOp>(loc, value, axis);
      value = b.create<triton::BroadcastOp>(loc, RankedTensorType::get(shape, element), value);
    }
    if (shape.size() > 1) {
      ReassociationIndices group;
      for (unsigned axis = 0; axis < shape.size(); ++axis) group.push_back(axis);
      value = b.create<tensor::CollapseShapeOp>(loc, value, ArrayRef<ReassociationIndices>{group});
    }
    Value part = b.create<tensor::ExtractSliceOp>(loc, value,
        SmallVector<OpFoldResult>{b.getIndexAttr(0)}, SmallVector<OpFoldResult>{mixed(size)}, SmallVector<OpFoldResult>{b.getIndexAttr(1)});
    Value insertOffset = b.create<arith::SelectOp>(loc, live, cursor, c(0));
    result = b.create<tensor::InsertSliceOp>(loc, part, result,
        SmallVector<OpFoldResult>{mixed(insertOffset)}, SmallVector<OpFoldResult>{mixed(size)}, SmallVector<OpFoldResult>{b.getIndexAttr(1)});
    cursor = add(cursor, size);
  }
  if (op.getMask() && op.getOther())
    result = b.create<arith::SelectOp>(loc, op.getMask(), result, op.getOther());
  if (clampGuard) {
    b.create<scf::YieldOp>(loc, result);
    b.setInsertionPointToStart(clampGuard.elseBlock());
    while (!fallbackScratch.empty())
      b.moveOpBefore(&fallbackScratch.front(), clampGuard.elseBlock(),
                     clampGuard.elseBlock()->end());
    b.setInsertionPointToEnd(clampGuard.elseBlock());
    b.create<scf::YieldOp>(loc, fallback.getResult());
    result = clampGuard.getResult(0);
    b.setInsertionPoint(op);
  }
  b.replaceOp(op, result);
  return success();
}

LogicalResult radixLoad(triton::LoadOp op, PatternRewriter &b) {
  if (succeeded(rectangularRadixLoad(op, b)))
    return success();
  return hierarchicalRadixLoad(op, b);
}
