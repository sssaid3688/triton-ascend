// Normalize proven block/lane coordinates before choosing a memory lowering.
// This uses the same nonnegative, nonoverflowing program-index domain as
// PtrAnalysis. Tensor arithmetic is checked at every original integer width;
// arbitrary signed parameters and divisibility hints alone are insufficient.
#include "CoordinateProof.h"
#include "TritonToStructured/PtrAnalysis.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <iterator>
#include <numeric>
#include <optional>
#include <type_traits>

namespace TritonToStructured {
namespace {
using namespace mlir;
using Interval = std::pair<int64_t, int64_t>;

std::optional<Interval> checkedInterval(Value value, __int128 lo,
                                      __int128 hi) {
  auto limits = coordinateProof::limits(value.getType());
  if (!limits || lo < limits->first || hi > limits->second || lo > hi)
    return {};
  return Interval{static_cast<int64_t>(lo), static_cast<int64_t>(hi)};
}

// Only expressions built entirely from static lane coordinates are admitted.
// Intervals may overestimate correlations between axes, which only rejects
// additional candidates; it cannot incorrectly equate two broadcast axes.
std::optional<Interval> laneInterval(Value value, unsigned &visits,
                                     unsigned depth = 0) {
  if (!value || ++visits > 256 || depth > 32)
    return {};
  if (auto n = coordinateProof::constant(value))
    return Interval{*n, *n};
  if (auto range = value.getDefiningOp<triton::MakeRangeOp>()) {
    if (range.getEnd() <= range.getStart())
      return {};
    return checkedInterval(value, range.getStart(), range.getEnd() - 1);
  }
  Operation *op = value.getDefiningOp();
  if (isa_and_nonnull<triton::SplatOp, triton::BroadcastOp,
                     triton::ExpandDimsOp, arith::ExtSIOp,
                     arith::IndexCastOp>(op)) {
    auto input = laneInterval(op->getOperand(0), visits, depth + 1);
    if (!input)
      return {};
    return checkedInterval(value, input->first, input->second);
  }
  if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp,
                      arith::DivSIOp, arith::RemSIOp>(op))
    return {};
  auto a = laneInterval(op->getOperand(0), visits, depth + 1);
  auto b = laneInterval(op->getOperand(1), visits, depth + 1);
  if (!a || !b)
    return {};
  if (isa<arith::AddIOp>(op))
    return checkedInterval(value, (__int128)a->first + b->first,
                           (__int128)a->second + b->second);
  if (isa<arith::SubIOp>(op))
    return checkedInterval(value, (__int128)a->first - b->second,
                           (__int128)a->second - b->first);
  if (isa<arith::MulIOp>(op)) {
    __int128 products[] = {(__int128)a->first * b->first,
                           (__int128)a->first * b->second,
                           (__int128)a->second * b->first,
                           (__int128)a->second * b->second};
    auto bounds = std::minmax_element(std::begin(products), std::end(products));
    return checkedInterval(value, *bounds.first, *bounds.second);
  }
  if (a->first < 0 || b->first != b->second || b->first <= 0)
    return {};
  int64_t divisor = b->first;
  if (isa<arith::DivSIOp>(op))
    return checkedInterval(value, a->first / divisor, a->second / divisor);
  if (a->first / divisor == a->second / divisor)
    return checkedInterval(value, a->first % divisor, a->second % divisor);
  return checkedInterval(value, 0, divisor - 1);
}

// A divisor of D which is established by the scalar expression, without
// consulting optional multiple_of annotations. Bounded products use int128.
int64_t commonDivisor(Value value, int64_t divisor, unsigned depth = 0) {
  if (depth > 16 || divisor == 1)
    return 1;
  if (auto n = coordinateProof::constant(value))
    return std::gcd(divisor, *n % divisor);
  if (auto ext = value.getDefiningOp<arith::ExtSIOp>())
    return commonDivisor(ext.getIn(), divisor, depth + 1);
  if (auto cast = value.getDefiningOp<arith::IndexCastOp>()) {
    auto from = coordinateProof::limits(cast.getIn().getType());
    auto to = coordinateProof::limits(value.getType());
    if (from && to && from->first >= to->first && from->second <= to->second)
      return commonDivisor(cast.getIn(), divisor, depth + 1);
    return 1;
  }
  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    auto a = commonDivisor(mul.getLhs(), divisor, depth + 1);
    auto b = commonDivisor(mul.getRhs(), divisor, depth + 1);
    return std::gcd(divisor, static_cast<int64_t>((__int128)a * b % divisor));
  }
  if (auto add = value.getDefiningOp<arith::AddIOp>())
    return std::gcd(commonDivisor(add.getLhs(), divisor, depth + 1),
                    commonDivisor(add.getRhs(), divisor, depth + 1));
  if (auto rem = value.getDefiningOp<arith::RemSIOp>()) {
    auto d = coordinateProof::constant(rem.getRhs());
    if (d && *d > 0)
      return std::gcd(commonDivisor(rem.getLhs(), divisor, depth + 1), *d);
  }
  if (auto div = value.getDefiningOp<arith::DivSIOp>()) {
    auto d = coordinateProof::constant(div.getRhs());
    if (d && *d > 0 && (__int128)*d * divisor <= INT64_MAX &&
        isKnownNonNegativeMultiple(div.getLhs(), *d)) {
      auto multiple = commonDivisor(div.getLhs(), *d * divisor, depth + 1);
      if (multiple % *d == 0)
        return multiple / *d;
    }
  }
  return 1;
}

Interval scalarInterval(Value value, unsigned depth = 0) {
  auto bounds = coordinateProof::scalarRange(value);
  if (depth < 16) {
    if (auto div = value.getDefiningOp<arith::DivSIOp>()) {
      auto d = coordinateProof::constant(div.getRhs());
      if (d && *d > 0) {
        auto input = scalarInterval(div.getLhs(), depth + 1);
        bounds = {input.first / *d, input.second / *d};
      }
    } else if (auto rem = value.getDefiningOp<arith::RemSIOp>()) {
      auto d = coordinateProof::constant(rem.getRhs());
      if (d && *d > 0) {
        auto input = scalarInterval(rem.getLhs(), depth + 1);
        bounds = {input.first < 0 ? -(*d - 1) : 0,
                  input.second > 0 ? *d - 1 : 0};
      }
    }
  }
  if (isKnownNonNegativeMultiple(value, 1))
    bounds.first = std::max<int64_t>(bounds.first, 0);
  return bounds;
}

// Repeated pass execution must not reinterpret the coordinate contract of
// an already segmented/composite access, including its explicit fallback.
// Check users before emitting anything; a bounded, ambiguous use graph simply
// keeps the original arithmetic. This adds no runtime branch or marker.
bool feedsCommittedAccess(Value value) {
  SmallVector<Operation *> pending;
  for (Operation *user : value.getUsers())
    pending.push_back(user);
  llvm::SmallPtrSet<Operation *, 32> seen;
  unsigned budget = 256;
  while (!pending.empty()) {
    Operation *user = pending.pop_back_val();
    if (!seen.insert(user).second)
      continue;
    if (!budget--)
      return true;
    if (user->hasAttr("tts.segmented") || user->hasAttr("tts.composite") ||
        user->hasAttr("tts.composite_fallback"))
      return true;
    if (user->getNumRegions() || !isMemoryEffectFree(user))
      continue;
    for (Value result : user->getResults())
      for (Operation *next : result.getUsers())
        pending.push_back(next);
  }
  return false;
}

template <typename Op> struct NormalizeBlockIndex : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rewriter) const override {
    constexpr bool isRem = std::is_same_v<Op, arith::RemSIOp>;
    auto type = dyn_cast<RankedTensorType>(op.getType());
    auto divisor = coordinateProof::constant(op.getRhs());
    if (!type || !type.hasStaticShape() || !divisor || *divisor <= 0)
      return failure();
    auto integer = dyn_cast<IntegerType>(type.getElementType());
    if (!integer || (integer.getWidth() != 32 && integer.getWidth() != 64))
      return failure();

    if (feedsCommittedAccess(op.getResult()))
      return failure();

    Value base, lane;
    std::optional<int64_t> staticBase;
    if (auto splat = op.getLhs().template getDefiningOp<triton::SplatOp>()) {
      // A scalar operation followed by a splat is exactly equivalent, including
      // negative inputs. The positive constant divisor excludes division traps.
      Value d = rewriter.create<arith::ConstantOp>(
          op.getLoc(), integer, rewriter.getIntegerAttr(integer, *divisor));
      Value scalar = rewriter.create<Op>(op.getLoc(), splat.getSrc(), d);
      rewriter.replaceOpWithNewOp<triton::SplatOp>(op, type, scalar);
      return success();
    }
    auto add = op.getLhs().template getDefiningOp<arith::AddIOp>();
    if (!add)
      return failure();
    for (unsigned side = 0; side < 2; ++side) {
      if (auto splat = add->getOperand(side).template getDefiningOp<triton::SplatOp>()) {
        base = splat.getSrc();
        lane = add->getOperand(1 - side);
        break;
      }
      if (auto value = coordinateProof::constant(add->getOperand(side))) {
        staticBase = *value;
        lane = add->getOperand(1 - side);
        break;
      }
    }
    if ((!base && !staticBase) || (staticBase && *staticBase < 0) ||
        (base && !isKnownNonNegativeMultiple(base, 1)))
      return failure();
    unsigned visits = 0;
    auto lanes = laneInterval(lane, visits);
    if (!lanes || lanes->first < 0)
      return failure();
    auto limits = coordinateProof::limits(type);
    auto bounds = staticBase ? Interval{*staticBase, *staticBase}
                             : scalarInterval(base);
    if (!limits || (__int128)bounds.second + lanes->second > limits->second)
      return failure();

    int64_t common = staticBase ? std::gcd(*staticBase, *divisor)
                               : commonDivisor(base, *divisor);
    // The original rectangular path already handles a statically aligned
    // complete tile. Keep its common coordinate shared by pointer and mask;
    // rewriting only the pointer remainder can hide that relationship. This
    // is a compile-time preservation rule, not a new runtime alignment test.
    if (staticBase && common == *divisor && lanes->first == 0 &&
        (__int128)lanes->second + 1 == type.getNumElements() &&
        type.getNumElements() % *divisor == 0)
      return failure();

    bool noBoundary = lanes->second < common;
    if (staticBase)
      noBoundary = (__int128)(*staticBase % *divisor) + lanes->second < *divisor;
    if (!noBoundary && common != *divisor)
      return failure();

    // All proofs are complete before emitting an operation. No runtime guard,
    // tensor carrier, mask change, memory operation, or loop is introduced.
    Value d = rewriter.create<arith::ConstantOp>(
        op.getLoc(), integer, rewriter.getIntegerAttr(integer, *divisor));
    if (!base)
      base = rewriter.create<arith::ConstantOp>(
          op.getLoc(), integer, rewriter.getIntegerAttr(integer, *staticBase));
    if (noBoundary) {
      Value scalar = rewriter.create<Op>(op.getLoc(), base, d);
      Value result = rewriter.create<triton::SplatOp>(op.getLoc(), type, scalar);
      if constexpr (isRem)
        result = rewriter.create<arith::AddIOp>(op.getLoc(), result, lane);
      rewriter.replaceOp(op, result);
      return success();
    }
    Value local = rewriter.create<Op>(op.getLoc(), lane, op.getRhs());
    if constexpr (isRem) {
      rewriter.replaceOp(op, local);
    } else {
      Value scalar = rewriter.create<Op>(op.getLoc(), base, d);
      Value splat = rewriter.create<triton::SplatOp>(op.getLoc(), type, scalar);
      rewriter.replaceOpWithNewOp<arith::AddIOp>(op, splat, local);
    }
    return success();
  }
};
} // namespace

void populateBlockIndexNormalizationPatterns(RewritePatternSet &patterns) {
  patterns.add<NormalizeBlockIndex<arith::DivSIOp>,
               NormalizeBlockIndex<arith::RemSIOp>>(patterns.getContext());
}
} // namespace TritonToStructured
