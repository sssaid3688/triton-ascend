// Proof that a tensor coordinate is one mathematical affine lattice in every
// original integer width. Scalar SSA values are opaque, already-evaluated bit
// patterns: scalar modular arithmetic is allowed, tensor wrap across lanes is
// not. Constraints are compile-time facts or explicit dominating scalar guards.
#ifndef TRITON_TO_STRUCTURED_COORDINATE_PROOF_H
#define TRITON_TO_STRUCTURED_COORDINATE_PROOF_H
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <algorithm>
#include <functional>
#include <optional>
namespace TritonToStructured {
namespace coordinateProof {
using namespace mlir;
struct Guard { Value scalar; int64_t lo, hi; };
inline std::optional<std::pair<int64_t, int64_t>> limits(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type)) type = shaped.getElementType();
  if (type.isIndex()) return std::pair<int64_t, int64_t>{INT64_MIN, INT64_MAX};
  auto integer = dyn_cast<IntegerType>(type);
  if (!integer || integer.getWidth() > 64 || integer.getWidth() < 2) return {};
  unsigned width = integer.getWidth();
  if (width == 64) return std::pair<int64_t, int64_t>{INT64_MIN, INT64_MAX};
  int64_t half = int64_t(1) << (width - 1);
  return std::pair<int64_t, int64_t>{-half, half - 1};
}
inline std::optional<int64_t> constant(Value v) {
  APInt n;
  if (matchPattern(v, m_ConstantInt(&n)) && n.getBitWidth() <= 64)
    return n.getSExtValue();
  if (auto op = v.getDefiningOp<arith::ConstantOp>())
    if (auto dense = dyn_cast<DenseIntElementsAttr>(op.getValue());
        dense && dense.isSplat() && dense.getElementType().getIntOrFloatBitWidth() <= 64)
      return dense.getSplatValue<APInt>().getSExtValue();
  return {};
}
inline bool merge(SmallVectorImpl<Guard> &guards, Guard guard) {
  for (auto &old : guards) if (old.scalar == guard.scalar) {
    old.lo = std::max(old.lo, guard.lo); old.hi = std::min(old.hi, guard.hi);
    return old.lo <= old.hi;
  }
  guards.push_back(guard); return guard.lo <= guard.hi;
}
// Modular arithmetic preserves power-of-two congruences even when its signed
// value wraps. In particular, an aligned origin plus a tile shorter than that
// power of two cannot cross the signed upper endpoint. This compile-time fact
// avoids adding guards to already-correct aligned mask paths.
inline unsigned zeroBits(Value value, unsigned depth = 0) {
  if (depth > 16) return 0;
  auto range = limits(value.getType());
  if (!range) return 0;
  unsigned width = value.getType().isIndex()
                       ? 64 : cast<IntegerType>(value.getType()).getWidth();
  APInt n;
  if (matchPattern(value, m_ConstantInt(&n))) return n.countTrailingZeros();
  auto *op = value.getDefiningOp();
  if (isa_and_nonnull<arith::MulIOp>(op))
    return std::min(width, zeroBits(op->getOperand(0), depth + 1) +
                           zeroBits(op->getOperand(1), depth + 1));
  if (isa_and_nonnull<arith::AddIOp, arith::SubIOp>(op))
    return std::min(zeroBits(op->getOperand(0), depth + 1),
                    zeroBits(op->getOperand(1), depth + 1));
  if (isa_and_nonnull<arith::ExtSIOp, arith::TruncIOp, arith::IndexCastOp>(op))
    return std::min(width, zeroBits(op->getOperand(0), depth + 1));
  return 0;
}
inline std::pair<int64_t, int64_t> scalarRange(Value value,
                                             unsigned depth = 0) {
  if (auto n = constant(value)) return {*n, *n};
  auto range = *limits(value.getType());
  if (depth < 16) {
    if (auto ext = value.getDefiningOp<arith::ExtSIOp>()) {
      if (limits(ext.getIn().getType()))
        range = scalarRange(ext.getIn(), depth + 1);
    } else if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
      auto input = limits(cast.getIn().getType());
      if (input && input->first >= range.first && input->second <= range.second)
        range = scalarRange(cast.getIn(), depth + 1);
    }
  }
  __int128 factor = (__int128)1 << zeroBits(value);
  __int128 lo = range.first, hi = range.second;
  __int128 first = lo / factor + (lo > 0 && lo % factor != 0);
  __int128 last = hi / factor - (hi < 0 && hi % factor != 0);
  return {(int64_t)(first * factor), (int64_t)(last * factor)};
}
struct AffineProof {
  struct Form { int64_t scalar = 0, lane = 0, offset = 0; };
  Value origin;
  int64_t lower = INT64_MIN, upper = INT64_MAX, block;
  unsigned visits = 0;
  explicit AffineProof(int64_t block) : block(block) {}
  static __int128 floor(__int128 n, __int128 d) {
    __int128 q = n / d; return q - (n < 0 && n % d != 0);
  }
  static __int128 ceil(__int128 n, __int128 d) {
    __int128 q = n / d; return q + (n > 0 && n % d != 0);
  }
  bool constrain(Form f, int64_t minimum, int64_t maximum) {
    __int128 delta = (__int128)f.lane * (block - 1);
    __int128 lo = (__int128)f.offset + std::min<__int128>(0, delta);
    __int128 hi = (__int128)f.offset + std::max<__int128>(0, delta);
    if (!f.scalar) return lo >= minimum && hi <= maximum;
    __int128 a = f.scalar, first, last;
    if (a > 0) {
      first = ceil((__int128)minimum - lo, a);
      last = floor((__int128)maximum - hi, a);
    } else {
      first = ceil(hi - (__int128)maximum, -a);
      last = floor(lo - (__int128)minimum, -a);
    }
    first = std::max<__int128>(first, lower);
    last = std::min<__int128>(last, upper);
    if (first > last || first > INT64_MAX || last < INT64_MIN) return false;
    lower = (int64_t)first; upper = (int64_t)last; return true;
  }
  static bool assign(int64_t &out, __int128 n) {
    if (n < INT64_MIN || n > INT64_MAX) return false;
    out = (int64_t)n; return true;
  }
  std::optional<Form> visit(Value value, unsigned depth = 0) {
    if (!value || ++visits > 256 || depth > 32) return {};
    auto range = limits(value.getType());
    if (!range) return {};
    Form result;
    if (auto n = constant(value)) result.offset = *n;
    else if (!isa<ShapedType>(value.getType())) {
      if (origin && origin != value) return {};
      if (!origin) {
        origin = value; auto inherent = scalarRange(value);
        lower = inherent.first; upper = inherent.second;
      }
      result.scalar = 1;
    } else if (auto splat = value.getDefiningOp<triton::SplatOp>())
      return visit(splat.getSrc(), depth + 1);
    else if (auto lane = value.getDefiningOp<triton::MakeRangeOp>()) {
      if (lane.getEnd() - lane.getStart() != block) return {};
      result.lane = 1; result.offset = lane.getStart();
    } else if (auto ext = value.getDefiningOp<arith::ExtSIOp>()) {
      auto input = visit(ext.getIn(), depth + 1); if (!input) return {};
      result = *input;
    } else if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
      auto input = visit(cast.getIn(), depth + 1); if (!input) return {};
      result = *input;
    } else if (auto broadcast = value.getDefiningOp<triton::BroadcastOp>())
      return visit(broadcast.getSrc(), depth + 1);
    else if (auto expand = value.getDefiningOp<triton::ExpandDimsOp>())
      return visit(expand.getSrc(), depth + 1);
    else {
      Operation *op = value.getDefiningOp();
      if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(op)) return {};
      auto a = visit(op->getOperand(0), depth + 1);
      auto b = visit(op->getOperand(1), depth + 1);
      if (!a || !b) return {};
      // Distinct broadcast axes cannot be identified as one lane symbol.
      if (a->lane && b->lane && op->getOperand(0) != op->getOperand(1)) return {};
      if (isa<arith::MulIOp>(op)) {
        if (a->scalar || a->lane) std::swap(a, b);
        if (a->scalar || a->lane) return {};
        if (!assign(result.scalar, (__int128)a->offset * b->scalar) ||
            !assign(result.lane, (__int128)a->offset * b->lane) ||
            !assign(result.offset, (__int128)a->offset * b->offset)) return {};
      } else {
        int sign = isa<arith::AddIOp>(op) ? 1 : -1;
        if (!assign(result.scalar, (__int128)a->scalar + (__int128)sign * b->scalar) ||
            !assign(result.lane, (__int128)a->lane + (__int128)sign * b->lane) ||
            !assign(result.offset, (__int128)a->offset + (__int128)sign * b->offset)) return {};
      }
    }
    if (!constrain(result, range->first, range->second)) return {};
    return result;
  }
  bool prove(Value value, bool nonnegative, SmallVectorImpl<Guard> &guards,
             bool onePast = false) {
    auto form = visit(value);
    if (!form) return false;
    if (nonnegative && !constrain(*form, 0, limits(value.getType())->second)) return false;
    // Mask interval parsers also materialize a one-past endpoint in index64.
    // i32's endpoint fits there; i64 MAX itself needs an exact original fallback.
    auto range = *limits(value.getType());
    if (onePast && form->lane && range.second == INT64_MAX &&
        !constrain(*form, range.first, INT64_MAX - 1)) return false;
    if (origin) {
      auto original = scalarRange(origin);
      if (lower != original.first || upper != original.second)
        return merge(guards, {origin, lower, upper});
    }
    return true;
  }
};
inline bool prove(Value value, bool nonnegative,
                  SmallVectorImpl<Guard> &guards, bool onePast = false) {
  int64_t extent = 1;
  Value rangeValue;
  unsigned visits = 0;
  std::function<bool(Value)> find = [&](Value v) {
    if (++visits > 256) return false;
    if (!isa<ShapedType>(v.getType())) return true;
    if (auto range = v.getDefiningOp<triton::MakeRangeOp>()) {
      if (rangeValue && rangeValue != v) return false;
      rangeValue = v; extent = range.getEnd() - range.getStart();
      return extent > 0;
    }
    if (auto *op = v.getDefiningOp())
      for (Value arg : op->getOperands()) if (!find(arg)) return false;
    return true;
  };
  return find(value) && AffineProof(extent).prove(value, nonnegative, guards, onePast);
}
} // namespace coordinateProof
} // namespace TritonToStructured
#endif
