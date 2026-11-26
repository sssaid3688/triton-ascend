// Exact, use-local analysis for composite integer memory addresses.
#include "CoordinateProof.h"
#include "TritonToStructured/MemOpConverter.h"
#include "TritonToStructured/SegmentPlan.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
using namespace mlir;
namespace TritonToStructured {
namespace {
struct Interval {
  int64_t lo, hi;
};
Type elementType(Value v) {
  auto t = dyn_cast<ShapedType>(v.getType());
  return t ? t.getElementType() : v.getType();
}
std::optional<int64_t> integer(Value v) {
  APInt n;
  if (matchPattern(v, m_ConstantInt(&n)) && n.getBitWidth() <= 64)
    return n.getSExtValue();
  if (auto c = v.getDefiningOp<arith::ConstantOp>())
    if (auto d = dyn_cast<DenseIntElementsAttr>(c.getValue()); d && d.isSplat())
      if (d.getElementType().getIntOrFloatBitWidth() <= 64)
        return d.getSplatValue<APInt>().getSExtValue();
  return {};
}
Value unbroadcast(Value v) {
  while (v) {
    if (auto b = v.getDefiningOp<triton::BroadcastOp>())
      v = b.getSrc();
    else if (auto e = v.getDefiningOp<triton::ExpandDimsOp>())
      v = e.getSrc();
    else
      break;
  }
  return v;
}
Interval full(Value v) {
  auto t = dyn_cast<IntegerType>(elementType(v));
  unsigned w = t ? t.getWidth() : 64;
  return w == 32 ? Interval{INT32_MIN, INT32_MAX}
                 : Interval{INT64_MIN, INT64_MAX};
}
struct Guard {
  Value scalar;
  int64_t lo, hi;
};
struct AccessDomain {
  llvm::DenseMap<Value, Interval> constraints, cache;
  SmallVector<Guard> guards;
  unsigned visits = 0;
  bool unsupported = false, empty = false, arithmeticOverflow = false;
  bool affineOrigin(Value v, Value &origin, int64_t &maximum,
                    unsigned depth = 0) {
    if (depth > 16)
      return false;
    v = unbroadcast(v);
    if (auto n = integer(v)) {
      maximum = *n;
      return true;
    }
    if (auto r = v.getDefiningOp<triton::MakeRangeOp>()) {
      maximum = r.getEnd() - 1;
      return true;
    }
    if (auto s = v.getDefiningOp<triton::SplatOp>()) {
      if (origin)
        return false;
      origin = s.getSrc();
      maximum = 0;
      return true;
    }
    if (auto a = v.getDefiningOp<arith::ExtSIOp>())
      return affineOrigin(a.getIn(), origin, maximum, depth + 1);
    if (auto a = v.getDefiningOp<arith::AddIOp>()) {
      int64_t x, y;
      if (!affineOrigin(a.getLhs(), origin, x, depth + 1) ||
          !affineOrigin(a.getRhs(), origin, y, depth + 1))
        return false;
      __int128 sum = (__int128)x + y;
      if (sum < INT64_MIN || sum > INT64_MAX)
        return false;
      maximum = (int64_t)sum;
      return true;
    }
    return false;
  }
  void mask(Value v) {
    if (!v || ++visits > 256) {
      unsupported |= visits > 256;
      return;
    }
    v = unbroadcast(v);
    if (auto a = v.getDefiningOp<arith::AndIOp>()) {
      mask(a.getLhs());
      mask(a.getRhs());
      return;
    }
    auto c = v.getDefiningOp<arith::CmpIOp>();
    if (!c)
      return;
    auto n = integer(c.getRhs());
    if (!n)
      return;
    Value x = unbroadcast(c.getLhs());
    auto [it, inserted] = constraints.try_emplace(x, full(x));
    auto &r = it->second;
    switch (c.getPredicate()) {
    case arith::CmpIPredicate::slt:
      if (*n != INT64_MIN)
        r.hi = std::min(r.hi, *n - 1);
      break;
    case arith::CmpIPredicate::sle:
      r.hi = std::min(r.hi, *n);
      break;
    case arith::CmpIPredicate::sge:
      r.lo = std::max(r.lo, *n);
      break;
    case arith::CmpIPredicate::sgt:
      if (*n != INT64_MAX)
        r.lo = std::max(r.lo, *n + 1);
      break;
    case arith::CmpIPredicate::eq:
      r.lo = std::max(r.lo, *n);
      r.hi = std::min(r.hi, *n);
      break;
    default:
      break;
    }
  }
  void maskRanges(Value v) {
    if (!v || ++visits > 256) {
      unsupported |= visits > 256;
      return;
    }
    v = unbroadcast(v);
    if (auto a = v.getDefiningOp<arith::AndIOp>()) {
      maskRanges(a.getLhs());
      maskRanges(a.getRhs());
    } else if (auto a = v.getDefiningOp<triton::TransOp>())
      maskRanges(a.getSrc());
    else if (auto a = v.getDefiningOp<arith::CmpIOp>()) {
      range(a.getLhs());
      range(a.getRhs());
    }
  }
  Interval range(Value v) {
    v = unbroadcast(v);
    if (auto i = cache.find(v); i != cache.end())
      return i->second;
    Interval r = full(v);
    if (++visits > 256) {
      unsupported = true;
      return r;
    }
    if (auto n = integer(v))
      r = {*n, *n};
    else if (!isa<ShapedType>(v.getType())) {
      cache[v] = r;
      return r;
    } else if (auto a = v.getDefiningOp<triton::MakeRangeOp>())
      r = {a.getStart(), a.getEnd() - 1};
    else if (auto a = v.getDefiningOp<triton::SplatOp>())
      r = range(a.getSrc());
    else if (auto a = v.getDefiningOp<arith::ExtSIOp>())
      r = range(a.getIn());
    else if (auto a = v.getDefiningOp<arith::AddIOp>()) {
      auto x = range(a.getLhs()), y = range(a.getRhs());
      // A scalar origin may be checked at runtime. This proves the tensor add
      // in its original width, without assuming pid multiplication cannot wrap.
      auto constrainOrigin = [&](Value origin, Interval other, Interval &out) {
        auto s = origin.getDefiningOp<triton::SplatOp>();
        if (!s || other.lo < 0 || other.hi < other.lo || other.hi > full(v).hi)
          return;
        auto t = dyn_cast<IntegerType>(s.getSrc().getType());
        if (!t || (t.getWidth() != 32 && t.getWidth() != 64))
          return;
        int64_t hi = full(v).hi - other.hi;
        if (out.lo < 0 || out.hi > hi) {
          guards.push_back({s.getSrc(), 0, hi});
          out = {0, hi};
        }
      };
      constrainOrigin(a.getLhs(), y, x);
      constrainOrigin(a.getRhs(), x, y);
      __int128 lo = (__int128)x.lo + y.lo, hi = (__int128)x.hi + y.hi;
      if (hi > r.hi && hi - r.hi <= INT64_MAX) {
        auto tighten = [&](Value expression, Interval &part,
                           Interval other) -> bool {
          if (other.lo != other.hi || other.lo < 0 || part.lo < 0)
            return false;
          Value origin;
          int64_t extent = 0;
          if (!affineOrigin(expression, origin, extent) || !origin)
            return false;
          __int128 target = (__int128)r.hi - other.hi - extent;
          if (target < 0 || target > INT64_MAX)
            return false;
          for (auto &guard : guards)
            if (guard.scalar == origin) {
              guard.hi = std::min(guard.hi, (int64_t)target);
              part.hi = std::min<int64_t>(part.hi, (int64_t)(target + extent));
              cache[unbroadcast(expression)] = part;
              return true;
            }
          return false;
        };
        if (tighten(a.getLhs(), x, y) || tighten(a.getRhs(), y, x))
          hi = (__int128)x.hi + y.hi;
      }
      if (lo >= r.lo && hi <= r.hi)
        r = {(int64_t)lo, (int64_t)hi};
      else
        arithmeticOverflow = true;
    } else if (auto a = v.getDefiningOp<arith::SubIOp>()) {
      auto x = range(a.getLhs()), y = range(a.getRhs());
      __int128 lo = (__int128)x.lo - y.hi, hi = (__int128)x.hi - y.lo;
      if (lo >= r.lo && hi <= r.hi)
        r = {(int64_t)lo, (int64_t)hi};
      else
        arithmeticOverflow = true;
    } else if (auto a = v.getDefiningOp<arith::MulIOp>()) {
      auto x = range(a.getLhs()), y = range(a.getRhs());
      __int128 products[] = {(__int128)x.lo * y.lo, (__int128)x.lo * y.hi,
                             (__int128)x.hi * y.lo, (__int128)x.hi * y.hi};
      auto mm = std::minmax_element(std::begin(products), std::end(products));
      if (*mm.first >= r.lo && *mm.second <= r.hi)
        r = {(int64_t)*mm.first, (int64_t)*mm.second};
      else
        arithmeticOverflow = true;
    } else if (auto a = v.getDefiningOp<arith::DivSIOp>()) {
      auto x = range(a.getLhs());
      auto d = integer(a.getRhs());
      if (d && *d > 0 && x.lo >= 0)
        r = {x.lo / *d, x.hi / *d};
    } else if (auto a = v.getDefiningOp<arith::RemSIOp>()) {
      auto x = range(a.getLhs());
      auto d = integer(a.getRhs());
      if (d && *d > 0 && x.lo >= 0)
        r = {0, std::min(x.hi, *d - 1)};
    } else if (auto a = v.getDefiningOp<arith::MinSIOp>()) {
      auto x = range(a.getLhs()), y = range(a.getRhs());
      r = {std::min(x.lo, y.lo), std::min(x.hi, y.hi)};
    } else if (auto a = v.getDefiningOp<arith::MaxSIOp>()) {
      auto x = range(a.getLhs()), y = range(a.getRhs());
      r = {std::max(x.lo, y.lo), std::max(x.hi, y.hi)};
    }
    if (auto it = constraints.find(v); it != constraints.end()) {
      r.lo = std::max(r.lo, it->second.lo);
      r.hi = std::min(r.hi, it->second.hi);
    }
    empty |= r.lo > r.hi;
    cache[v] = r;
    return r;
  }
};
struct CoordinateMap {
  AccessDomain &domain;
  PatternRewriter &rewriter;
  CoordinateMap(AccessDomain &domain, PatternRewriter &rewriter)
      : domain(domain), rewriter(rewriter) {}
  llvm::DenseMap<Value, Value> values;
  unsigned nodes = 0, removed = 0;
  bool failed = false, hasClamp = false;
  SmallVector<Value> coordinates;
  Value rewrite(Value v) {
    if (auto it = values.find(v); it != values.end())
      return it->second;
    if (++nodes > 256) {
      failed = true;
      return v;
    }
    auto *op = v.getDefiningOp();
    if (!op || !isa<RankedTensorType>(v.getType()))
      return v;
    Value keep;
    if (isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op))
      domain.range(v);
    if (isa<arith::DivSIOp, arith::RemSIOp>(op)) {
      Value coordinate = op->getOperand(0);
      while (auto *inner = coordinate.getDefiningOp()) {
        if (!isa<arith::DivSIOp, arith::RemSIOp>(inner)) break;
        coordinate = inner->getOperand(0);
      }
      coordinates.push_back(coordinate);
      auto r = domain.range(op->getOperand(0));
      auto d = integer(op->getOperand(1));
      if (!d || *d <= 0 || r.lo < 0 || r.hi < r.lo)
        failed = true;
    }
    if (auto m = dyn_cast<arith::MinSIOp>(op)) {
      hasClamp = true;
      auto a = domain.range(m.getLhs()), b = domain.range(m.getRhs());
      if (a.lo <= a.hi && b.lo <= b.hi) {
        if (a.hi <= b.lo)
          keep = m.getLhs();
        else if (b.hi <= a.lo)
          keep = m.getRhs();
      }
    } else if (auto m = dyn_cast<arith::MaxSIOp>(op)) {
      hasClamp = true;
      auto a = domain.range(m.getLhs()), b = domain.range(m.getRhs());
      if (a.lo <= a.hi && b.lo <= b.hi) {
        if (a.lo >= b.hi)
          keep = m.getLhs();
        else if (b.lo >= a.hi)
          keep = m.getRhs();
      }
    }
    if (keep) {
      ++removed;
      return values[v] = rewrite(keep);
    }
    if (!isa<triton::AddPtrOp, triton::BroadcastOp, triton::ExpandDimsOp,
             triton::TransOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::DivSIOp, arith::RemSIOp, arith::MinSIOp, arith::MaxSIOp,
             arith::ExtSIOp>(op))
      return values[v] = v;
    IRMapping mapping;
    bool changed = false;
    for (Value arg : op->getOperands()) {
      auto w = rewrite(arg);
      mapping.map(arg, w);
      changed |= w != arg;
    }
    return values[v] = changed ? rewriter.clone(*op, mapping)->getResult(0) : v;
  }
};

// Mask interval/existence reasoning needs the same original-width proof as
// periodic addresses. Final comparisons such as x >= 0 do not prove that an
// earlier narrow add did not wrap. Unknown/non-affine mask arithmetic retains
// the original operation; static affine cases add no IR, dynamic cases add only
// the scalar bounds needed for exact lane arithmetic.
bool proveCompositeCoordinates(CoordinateMap &map, Value mask) {
  SmallVector<coordinateProof::Guard> guards;
  for (Value coordinate : map.coordinates)
    if (!coordinateProof::prove(coordinate, true, guards)) return false;
  unsigned visits = 0;
  std::function<bool(Value)> checkOperand = [&](Value value) {
    value = unbroadcast(value);
    bool nonnegative = false;
    while (auto *op = value.getDefiningOp()) {
      if (!isa<arith::DivSIOp, arith::RemSIOp>(op)) break;
      nonnegative = true;
      value = unbroadcast(op->getOperand(0));
    }
    return coordinateProof::prove(value, nonnegative, guards, true);
  };
  std::function<bool(Value)> checkMask = [&](Value value) {
    if (!value || ++visits > 256) return !value;
    value = unbroadcast(value);
    if (integer(value)) return true;
    if (auto conjunction = value.getDefiningOp<arith::AndIOp>())
      return checkMask(conjunction.getLhs()) && checkMask(conjunction.getRhs());
    auto comparison = value.getDefiningOp<arith::CmpIOp>();
    return comparison && checkOperand(comparison.getLhs()) &&
           checkOperand(comparison.getRhs());
  };
  if (!checkMask(mask)) return false;
  for (auto guard : guards) {
    bool found = false;
    for (auto &old : map.domain.guards) if (old.scalar == guard.scalar) {
      old.lo = std::max(old.lo, guard.lo); old.hi = std::min(old.hi, guard.hi);
      if (old.lo > old.hi) return false;
      found = true; break;
    }
    if (!found) map.domain.guards.push_back({guard.scalar, guard.lo, guard.hi});
  }
  return map.domain.guards.size() <= 6;
}

// The legacy mask parser creates scalar arithmetic at the mask's defining op.
// Copy pure mask producers into the transaction so even failed parsing cannot
// leave arithmetic in the original block.
Value localMask(Value v, PatternRewriter &b, IRMapping &map, unsigned &budget) {
  if (!v)
    return v;
  if (map.contains(v))
    return map.lookup(v);
  auto *op = v.getDefiningOp();
  if (!op || !isMemoryEffectFree(op) || op->getNumRegions())
    return v;
  if (!budget)
    return {};
  --budget;
  for (Value arg : op->getOperands()) {
    Value copy = localMask(arg, b, map, budget);
    if (!copy)
      return {};
    map.map(arg, copy);
  }
  auto *copy = b.clone(*op, map);
  for (auto pair : llvm::zip(op->getResults(), copy->getResults()))
    map.map(std::get<0>(pair), std::get<1>(pair));
  return map.lookup(v);
}

LogicalResult sharedMaskLoad(triton::LoadOp op, PatternRewriter &b,
                             bool optimize) {
  if (!op.getMask())
    return failure();
  MemOpConverter::MemOpTransformer tf(
      MemOpConverter::MemOpTransformer::MemType::load, optimize);
  Value ptr = tf.createNewPtr(op.getPtr(), op.getLoc(), b);
  if (!ptr || !tf.ptrState.shouldLinearize || tf.ptrState.isPermuted ||
      tf.ptrState.stateInfo.size() > 6 ||
      failed(tf.maskState.parse(op.getMask(), op.getLoc(), b)))
    return failure();
  auto &ps = tf.ptrState;
  SmallVector<dimInfo> mapped;
  size_t cursor = 0;
  bool compressed = false;
  for (const auto &m : tf.maskState.stateInfo) {
    if (cursor == ps.stateInfo.size())
      return failure();
    size_t axis = ps.stateInfo[cursor].dimIndex;
    int64_t product = 1;
    SmallVector<StateInfo> group;
    while (cursor < ps.stateInfo.size() &&
           ps.stateInfo[cursor].dimIndex == axis) {
      const auto &s = ps.stateInfo[cursor++];
      auto extent = getIntAttr(s.shape);
      if (!extent || *extent <= 0 || product > INT32_MAX / *extent)
        return failure();
      product *= *extent;
      group.push_back(s);
    }
    if (getIntAttr(m.shape) != product || group.empty())
      return failure();
    // A single upper bound has an exact existential projection onto the last
    // coordinate: the earliest repeated lane is the first one. The final
    // select restores each lane's original mask and arbitrary `other`.
    for (size_t i = 0; i + 1 < group.size(); ++i)
      if (!isZero(group[i].stride))
        return failure();
    if (isZero(group.back().stride))
      return failure();
    if (group.size() > 1 && !m.hasBroadCast &&
        m.currentType != dimInfo::CompareType::slt)
      return failure();
    dimInfo next = m;
    next.shape = group.back().shape;
    next.dimIndex = mapped.size();
    mapped.push_back(next);
    compressed |= group.size() > 1;
  }
  if (!compressed || cursor != ps.stateInfo.size())
    return failure();
  tf.maskState.stateInfo = mapped;
  Value mask = tf.maskState.createNewMask(op.getLoc(), b);
  if (!mask)
    return failure();
  auto read = b.create<triton::LoadOp>(op.getLoc(), ptr, mask, Value(),
                                       op.getCache(), op.getEvict(), false);
  read->setAttr("tts.composite", b.getUnitAttr());
  Value result = read;
  SmallVector<int64_t> restoredShape;
  for (auto [axis, info] : llvm::enumerate(ps.stateInfo)) {
    restoredShape.push_back(*getIntAttr(info.shape));
    if (isZero(info.stride))
      result = b.create<triton::ExpandDimsOp>(op.getLoc(), result, axis);
  }
  result = b.create<triton::BroadcastOp>(
      op.getLoc(),
      RankedTensorType::get(
          restoredShape, cast<RankedTensorType>(op.getType()).getElementType()),
      result);
  result = tf.materializeImplicitReshape(result, op.getLoc(), b);
  tf.maskState.newMask = {};
  result = tf.materializeImplicitSelect(result, op.getMask(), op.getOther(),
                                        op.getLoc(), b);
  b.replaceOp(op, result);
  return success();
}

// Downstream scalar load lowering can materialize a load before a select.
// Keep inactive compressed addresses behind real control flow, so an empty
// logical domain performs no global read even when its pointer is invalid.
Value guardedCompositeScalarLoad(triton::LoadOp original, Value pointer,
                                 Value active, PatternRewriter &b) {
  Location loc = original.getLoc();
  Type element = cast<RankedTensorType>(original.getType()).getElementType();
  auto emit = [&]() -> Value {
    auto read = b.create<triton::LoadOp>(loc, pointer, Value(), Value(),
        original.getCache(), original.getEvict(), false);
    read->setAttr("tts.composite", b.getUnitAttr());
    return read;
  };
  if (!active)
    return emit();
  auto branch = b.create<scf::IfOp>(loc, TypeRange{element}, active, true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(branch.thenBlock());
    b.create<scf::YieldOp>(loc, emit());
    b.setInsertionPointToStart(branch.elseBlock());
    Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(element));
    b.create<scf::YieldOp>(loc, zero);
  }
  return branch.getResult(0);
}

LogicalResult uniformLoad(triton::LoadOp op, PatternRewriter &b,
                          bool optimize) {
  auto ap = op.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!ap || !integer(ap.getOffset()))
    return failure();
  auto ps = ap.getPtr().getDefiningOp<triton::SplatOp>();
  if (!ps || !isa<triton::PointerType>(ps.getSrc().getType()))
    return failure();
  Location loc = op.getLoc();
  Value active;
  auto idx = [&](OpFoldResult v) -> Value {
    if (auto n = getIntAttr(v))
      return b.create<arith::ConstantIndexOp>(loc, *n);
    Value x = cast<Value>(v);
    return x.getType().isIndex()
               ? x
               : b.create<arith::IndexCastOp>(loc, b.getIndexType(), x)
                     .getResult();
  };
  if (op.getMask()) {
    if (auto n = integer(op.getMask()))
      active = b.create<arith::ConstantOp>(loc, b.getBoolAttr(*n != 0));
    else {
      MaskState state;
      if (failed(state.parse(op.getMask(), loc, b)) || state.stateInfo.empty())
        return failure();
      for (auto &m : state.stateInfo) {
        if (m.hasBroadCast)
          continue;
        auto size = getIntAttr(m.shape);
        if (!size || *size <= 0 || !m.offset || !m.rhs)
          return failure();
        Value bound = idx(m.rhs), origin = idx(m.offset);
        arith::CmpIPredicate pred;
        if (m.currentType == dimInfo::CompareType::slt)
          pred = arith::CmpIPredicate::slt;
        else if (m.currentType == dimInfo::CompareType::sge) {
          pred = arith::CmpIPredicate::sge;
          origin = b.createOrFold<arith::AddIOp>(
              loc, origin, b.create<arith::ConstantIndexOp>(loc, *size - 1));
        } else
          return failure();
        Value cmp = b.create<arith::CmpIOp>(loc, pred, origin, bound);
        active = active ? b.create<arith::AndIOp>(loc, active, cmp).getResult()
                        : cmp;
      }
      if (!active)
        return failure();
    }
  }
  auto address = *integer(ap.getOffset());
  Type it = elementType(ap.getOffset());
  Value offset =
      b.create<arith::ConstantOp>(loc, b.getIntegerAttr(it, address));
  Value ptr = b.create<triton::AddPtrOp>(loc, ps.getSrc().getType(),
                                         ps.getSrc(), offset);
  Value read = guardedCompositeScalarLoad(op, ptr, active, b);
  Value result = b.create<triton::SplatOp>(loc, op.getType(), read);
  if (op.getMask() && op.getOther())
    result =
        b.create<arith::SelectOp>(loc, op.getMask(), result, op.getOther());
  b.replaceOp(op, result);
  return success();
}
// Saturation reuses the bounded coordinate parser defined in CompositeRadix.
// clang-format off
#include "CompositeRadix.inc"
#include "CompositeClamp.inc"
#include "CompositeMask.inc"
// clang-format on

template <class Op>
LogicalResult acceptPrunedRectangle(Op op, PatternRewriter &b, bool optimize) {
  PtrAnalysis analysis(optimize);
  PtrState state;
  if (failed(analysis.visitOperand(op.getPtr(), state, op.getLoc(), b)) ||
      state.shouldLinearize)
    return failure();
  if (op.getMask()) {
    unsigned nodes = 0;
    auto shape = cast<RankedTensorType>(op.getPtr().getType()).getShape();
    std::function<bool(Value)> rectangular = [&](Value v) -> bool {
      if (++nodes > 256)
        return false;
      if (integer(v))
        return true;
      if (auto a = v.getDefiningOp<arith::AndIOp>())
        return rectangular(a.getLhs()) && rectangular(a.getRhs());
      MaskState mask;
      if (failed(mask.parse(v, op.getLoc(), b)) ||
          mask.stateInfo.size() != shape.size())
        return false;
      for (auto [axis, info] : llvm::enumerate(mask.stateInfo))
        if (!info.hasBroadCast && getIntAttr(info.shape) != shape[axis])
          return false;
      return true;
    };
    if (!rectangular(op.getMask()))
      return failure();
  }
  if constexpr (std::is_same_v<Op, triton::StoreOp>) {
    SmallVector<std::pair<int64_t, int64_t>> axes;
    for (auto &info : state.stateInfo) {
      auto size = getIntAttr(info.shape), stride = getIntAttr(info.stride);
      if (!size || !stride)
        return failure();
      if (*size > 1) {
        if (*stride <= 0)
          return failure();
        axes.push_back({*stride, *size});
      }
    }
    llvm::sort(axes);
    __int128 span = 0;
    for (auto [stride, size] : axes) {
      if (stride <= span)
        return failure();
      span += (__int128)stride * (size - 1);
      if (span > INT32_MAX)
        return failure();
    }
  }
  op->setAttr("tts.composite", b.getUnitAttr());
  return success();
}

#include "CompositeOrigin.inc"

template <class Op> struct CompositePattern : OpRewritePattern<Op> {
  bool optimize;
  CompositePattern(MLIRContext *ctx, bool optimize)
      : OpRewritePattern<Op>(ctx), optimize(optimize) {}
  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    constexpr bool load = std::is_same_v<Op, triton::LoadOp>;
    if (op->hasAttr("tts.composite_fallback") || op->hasAttr("tts.composite") ||
        op->hasAttr("tts.segmented"))
      return failure();
    if constexpr (load)
      if (op.getIsVolatile())
        return failure();
    auto type = dyn_cast<RankedTensorType>(op.getPtr().getType());
    if (!type || type.getEncoding() || !type.hasStaticShape() ||
        type.getRank() > 3)
      return failure();
    bool otherUnobserved = false;
    if constexpr (load) {
      // A direct store with the identical lane mask cannot observe `other`.
      // Removing it here avoids a second whole-tile initialization/selection
      // after the exact masked reads have been assembled.
      if (op.getOther() && op.getMask() && op->hasOneUse())
        if (auto store = dyn_cast<triton::StoreOp>(*op->getUsers().begin()))
          otherUnobserved = store.getValue() == op.getResult() &&
                            store.getMask() == op.getMask();
    }
    Block scratch;
    PatternRewriter local(rewriter.getContext());
    local.setInsertionPointToEnd(&scratch);
    Value analyzedPtr = op.getPtr(), analyzedMask = op.getMask();
    SmallVector<Guard> normalizationGuards;
    bool normalizedOrigin = hasCompositeOrigins(analyzedPtr, analyzedMask);
    if (normalizedOrigin) {
      IRMapping origins;
      unsigned budget = 256;
      analyzedPtr = localMask(analyzedPtr, local, origins, budget);
      analyzedMask = localMask(analyzedMask, local, origins, budget);
      if (!analyzedPtr || (op.getMask() && !analyzedMask))
        return failure();
      normalizeCompositeOrigins(scratch, analyzedPtr, analyzedMask, local,
                                normalizationGuards);
    }
    AccessDomain domain;
    domain.guards.append(normalizationGuards.begin(), normalizationGuards.end());
    domain.mask(analyzedMask);
    // Contradictory comparisons on the identical SSA coordinate are false
    // independently of arithmetic or origin guards. Do not conflate this with
    // an empty interval inferred under runtime assumptions below.
    bool contradictory = llvm::any_of(domain.constraints, [](const auto &entry) {
      return entry.second.lo > entry.second.hi;
    });
    bool unconditionalEmpty = contradictory;
    if (contradictory && !normalizationGuards.empty()) {
      // Mixed-width normalization is conditional. Only a contradiction in the
      // original mask may bypass its guards; other empty facts stay in then.
      AccessDomain originalMask;
      originalMask.mask(op.getMask());
      unconditionalEmpty = llvm::any_of(originalMask.constraints, [](const auto &entry) {
        return entry.second.lo > entry.second.hi;
      });
      domain.empty = !unconditionalEmpty;
    }
    if (unconditionalEmpty) {
      if constexpr (load) {
        Value result = op.getOther();
        if (!result)
          result = rewriter.create<tensor::EmptyOp>(
              op.getLoc(), type.getShape(),
              cast<RankedTensorType>(op.getType()).getElementType());
        rewriter.replaceOp(op, result);
      } else rewriter.eraseOp(op);
      return success();
    }
    domain.maskRanges(analyzedMask);
    CoordinateMap map{domain, local};
    Value ptr = map.rewrite(analyzedPtr);
    if (!proveCompositeCoordinates(map, analyzedMask))
      return failure();
    if (domain.empty && !domain.unsupported && domain.guards.empty()) {
      if constexpr (load) {
        Value result = op.getOther();
        if (!result)
          result = rewriter.create<tensor::EmptyOp>(
              op.getLoc(), type.getShape(),
              cast<RankedTensorType>(op.getType()).getElementType());
        rewriter.replaceOp(op, result);
      } else
        rewriter.eraseOp(op);
      return success();
    }
    if ((map.failed && !domain.empty) || domain.unsupported ||
        domain.guards.size() > 6)
      return failure();
    IRMapping maskMap;
    // The normalized roots and any pruned producers are already private.
    if (normalizedOrigin)
      for (Operation &x : scratch)
        for (Value value : x.getResults())
          maskMap.map(value, value);
    unsigned budget = 256;
    ptr = localMask(ptr, local, maskMap, budget);
    if (!ptr)
      return failure();
    Value mask = localMask(analyzedMask, local, maskMap, budget);
    if (op.getMask() && !mask)
      return failure();
    auto clone = cast<Op>(local.clone(*op));
    clone.getPtrMutable().assign(ptr);
    if constexpr (load)
      if (otherUnobserved)
        clone.getOtherMutable().clear();
    if (mask)
      clone.getMaskMutable().assign(mask);
    Value result;
    Operation *sink = nullptr;
    if constexpr (load)
      sink = local.create<UnrealizedConversionCastOp>(
          op.getLoc(), TypeRange{op.getType()}, ValueRange{clone.getResult()});
    local.setInsertionPoint(clone);
    LogicalResult status = failure();
    // Empty only under the proven origin guards: emit no candidate access,
    // while retaining the exact original operation in the outer else branch.
    // A static contradiction was handled separately before range analysis.
    if (domain.empty) {
      if constexpr (load) {
        Value emptyResult = clone.getOther();
        if (!emptyResult)
          emptyResult = local.create<tensor::EmptyOp>(
              op.getLoc(), type.getShape(),
              cast<RankedTensorType>(clone.getType()).getElementType());
        local.replaceOp(clone, emptyResult);
      } else local.eraseOp(clone);
      status = success();
    }
    if (failed(status) && map.removed && !domain.arithmeticOverflow) {
      if constexpr (load)
        status = MemOpConverter::LoadConverter(rewriter.getContext(), optimize,
                                               false)
                     .matchAndRewrite(clone, local);
      else
        status = MemOpConverter::StoreConverter(rewriter.getContext(), optimize,
                                                false)
                     .matchAndRewrite(clone, local);
    }
    if constexpr (load)
      if (failed(status) && !domain.arithmeticOverflow)
        status = sharedMaskLoad(clone, local, optimize);
    if constexpr (load)
      if (failed(status) && !domain.arithmeticOverflow)
        status = intervalSharedMaskLoad(clone, local, optimize);
    // Monotone saturated quotients need one exact contiguous read, including
    // boundary tiles. Try this before the more general hierarchical guard.
    // All matching and capacity checks precede emission in saturatedLoad.
    if constexpr (load)
      if (failed(status))
        status = saturatedLoad(clone, local, domain);
    if constexpr (load)
      if (failed(status))
        status = radixLoad(clone, local);
    if constexpr (load)
      if (failed(status) && map.removed)
        status = uniformLoad(clone, local, optimize);
    if (failed(status) && map.removed && !domain.arithmeticOverflow)
      status = acceptPrunedRectangle(clone, local, optimize);
    if (failed(status))
      return failure();
    if constexpr (load) {
      result = sink->getOperand(0);
      local.eraseOp(sink);
    }
    unsigned memory = 0;
    scratch.walk([&](Operation *x) {
      memory += isa<triton::LoadOp, triton::StoreOp>(x);
    });
    if (memory + (domain.guards.empty() ? 0 : 1) > 8)
      return failure();
    // Only newly accepted composite candidates may forward their broadcast
    // assembly into the destination. Existing segmented paths are unchanged.
    scratch.walk([&](tensor::InsertSliceOp insert) {
      insert->setAttr("tts.composite_piece", local.getUnitAttr());
    });
    if (domain.guards.empty()) {
      while (!scratch.empty())
        rewriter.moveOpBefore(&scratch.front(), op);
      if constexpr (load)
        rewriter.replaceOp(op, result);
      else
        rewriter.eraseOp(op);
      return success();
    }
    // Keep the expensive tensor address expression inside the fallback. If it
    // stays outside scf.if, the fast path still pays every original div/rem.
    // Prepare this block before committing, so a budget failure is reversible.
    Block fallbackScratch;
    PatternRewriter fallbackBuilder(rewriter.getContext());
    fallbackBuilder.setInsertionPointToEnd(&fallbackScratch);
    IRMapping fallbackMap;
    unsigned fallbackBudget = 256;
    Value fallbackPtr =
        localMask(op.getPtr(), fallbackBuilder, fallbackMap, fallbackBudget);
    Value fallbackMask =
        localMask(op.getMask(), fallbackBuilder, fallbackMap, fallbackBudget);
    if (!fallbackPtr || (op.getMask() && !fallbackMask))
      return failure();
    auto fallback = cast<Op>(fallbackBuilder.clone(*op));
    fallback.getPtrMutable().assign(fallbackPtr);
    if constexpr (load)
      if (otherUnobserved)
        fallback.getOtherMutable().clear();
    if (fallbackMask)
      fallback.getMaskMutable().assign(fallbackMask);
    fallback->setAttr("tts.composite_fallback", rewriter.getUnitAttr());
    SmallVector<Guard> activeGuards;
    for (const Guard &guard : domain.guards) {
      auto inherent = coordinateProof::scalarRange(guard.scalar);
      if (guard.lo > inherent.first || guard.hi < inherent.second)
        activeGuards.push_back(guard);
    }
    SmallVector<Operation *> guardScalars;
    if (!compositeGuardScalars(activeGuards, scratch, guardScalars))
      return failure();
    for (Operation *scalar : guardScalars)
      rewriter.moveOpBefore(scalar, op);
    Value condition;
    auto appendCheck = [&](Value check) {
      condition = condition ? rewriter.create<arith::AndIOp>(op.getLoc(),
                                                             condition, check)
                            : check;
    };
    for (auto &g : activeGuards) {
      auto inherent = coordinateProof::scalarRange(g.scalar);
      if (g.lo > inherent.first) {
        Value lo = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(g.scalar.getType(), g.lo));
        appendCheck(rewriter.create<arith::CmpIOp>(
            op.getLoc(), arith::CmpIPredicate::sge, g.scalar, lo));
      }
      if (g.hi < inherent.second) {
        Value hi = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(g.scalar.getType(), g.hi));
        appendCheck(rewriter.create<arith::CmpIOp>(
            op.getLoc(), arith::CmpIPredicate::sle, g.scalar, hi));
      }
    }
    if (!condition)
      condition = rewriter.create<arith::ConstantOp>(
          op.getLoc(), rewriter.getBoolAttr(true));
    SmallVector<Type> types;
    if constexpr (load)
      types.push_back(op.getType());
    auto branch =
        rewriter.create<scf::IfOp>(op.getLoc(), types, condition, true);
    branch->setAttr("tts.composite_guard", rewriter.getUnitAttr());
    {
      OpBuilder::InsertionGuard guard(rewriter);
      auto *block = branch.thenBlock();
      if (!block->empty())
        rewriter.eraseOp(block->getTerminator());
      rewriter.setInsertionPointToEnd(block);
      while (!scratch.empty())
        rewriter.moveOpBefore(&scratch.front(), block, block->end());
      if constexpr (load)
        rewriter.create<scf::YieldOp>(op.getLoc(), result);
      else
        rewriter.create<scf::YieldOp>(op.getLoc());
      block = branch.elseBlock();
      if (!block->empty())
        rewriter.eraseOp(block->getTerminator());
      rewriter.setInsertionPointToEnd(block);
      while (!fallbackScratch.empty())
        rewriter.moveOpBefore(&fallbackScratch.front(), block, block->end());
      if constexpr (load)
        rewriter.create<scf::YieldOp>(op.getLoc(), fallback.getResult());
      else
        rewriter.create<scf::YieldOp>(op.getLoc());
    }
    rewriter.replaceOp(op, branch.getResults());
    return success();
  }
};
template <class Op> struct TransposedCompositePattern : OpRewritePattern<Op> {
  bool optimize;
  TransposedCompositePattern(MLIRContext *ctx, bool optimize)
      : OpRewritePattern<Op>(ctx, PatternBenefit(2)), optimize(optimize) {}
  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    constexpr bool load = std::is_same_v<Op, triton::LoadOp>;
    if (op->hasAttr("tts.composite") || op->hasAttr("tts.composite_fallback") ||
        op->hasAttr("tts.segmented"))
      return failure();
    if constexpr (load)
      if (op.getIsVolatile())
        return failure();
    auto trans = op.getPtr().template getDefiningOp<triton::TransOp>();
    if (!trans)
      return failure();
    auto ptrType = dyn_cast<RankedTensorType>(trans.getSrc().getType());
    if (!ptrType || ptrType.getRank() > 3 || ptrType.getEncoding())
      return failure();
    Value mask;
    if (op.getMask()) {
      auto m = op.getMask().template getDefiningOp<triton::TransOp>();
      if (!m || m.getOrder() != trans.getOrder())
        return failure();
      mask = m.getSrc();
    }
    Value value;
    if constexpr (!load) {
      auto v = op.getValue().template getDefiningOp<triton::TransOp>();
      if (!v || v.getOrder() != trans.getOrder())
        return failure();
      value = v.getSrc();
    }
    Block scratch;
    PatternRewriter local(rewriter.getContext());
    local.setInsertionPointToEnd(&scratch);
    IRMapping mapping;
    unsigned budget = 256;
    Value ptr = localMask(trans.getSrc(), local, mapping, budget);
    mask = localMask(mask, local, mapping, budget);
    if (!ptr || (op.getMask() && !mask))
      return failure();
    auto clone = cast<Op>(local.clone(*op));
    clone.getPtrMutable().assign(ptr);
    if (mask)
      clone.getMaskMutable().assign(mask);
    Operation *sink = nullptr;
    if constexpr (load) {
      auto resultType = RankedTensorType::get(
          ptrType.getShape(),
          cast<RankedTensorType>(op.getType()).getElementType());
      clone.getOtherMutable().clear();
      clone.getResult().setType(resultType);
      sink = local.create<UnrealizedConversionCastOp>(
          op.getLoc(), TypeRange{resultType}, ValueRange{clone.getResult()});
    } else
      clone.getValueMutable().assign(value);
    local.setInsertionPoint(clone);
    LogicalResult status = failure();
    if constexpr (load)
      status =
          MemOpConverter::LoadConverter(rewriter.getContext(), optimize, false)
              .matchAndRewrite(clone, local);
    else
      status =
          MemOpConverter::StoreConverter(rewriter.getContext(), optimize, false)
              .matchAndRewrite(clone, local);
    if (failed(status))
      status = CompositePattern<Op>(rewriter.getContext(), optimize)
                   .matchAndRewrite(clone, local);
    if (failed(status))
      return failure();
    Value result;
    if constexpr (load) {
      result = sink->getOperand(0);
      local.eraseOp(sink);
      local.setInsertionPointToEnd(&scratch);
      result = local.create<triton::TransOp>(op.getLoc(), op.getType(), result,
                                             trans.getOrder());
      if (op.getMask() && op.getOther())
        result = local.create<arith::SelectOp>(op.getLoc(), op.getMask(),
                                               result, op.getOther());
    }
    unsigned memory = 0;
    scratch.walk([&](Operation *x) {
      memory += isa<triton::LoadOp, triton::StoreOp>(x);
    });
    if (memory > 8)
      return failure();
    while (!scratch.empty())
      rewriter.moveOpBefore(&scratch.front(), op);
    if constexpr (load)
      rewriter.replaceOp(op, result);
    else
      rewriter.eraseOp(op);
    return success();
  }
};
} // namespace
void populateCompositeAccessPatterns(RewritePatternSet &patterns,
                                     bool optimize) {
  patterns
      .add<CompositePattern<triton::LoadOp>, CompositePattern<triton::StoreOp>>(
          patterns.getContext(), optimize);
  patterns.add<TransposedCompositePattern<triton::LoadOp>,
               TransposedCompositePattern<triton::StoreOp>>(
      patterns.getContext(), optimize);
}
} // namespace TritonToStructured
