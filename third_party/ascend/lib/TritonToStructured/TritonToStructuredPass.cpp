/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "TritonToStructured/TritonToStructuredPass.h"

#include <cassert>
#include <cstdint>
#include <optional>

#include "Utils/InterleaveOptimization.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "TritonToStructured/CannonicalizerConverter.h"
#include "TritonToStructured/MemOpConverter.h"
#include "TritonToStructured/PtrAnalysis.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

namespace TritonToStructured {
void populateBlockIndexNormalizationPatterns(RewritePatternSet &);
}

#define DEBUG_TYPE "triton-to-structured"

using namespace mlir;
using namespace triton;

void TritonToStructuredPass::getDependentDialects(
    DialectRegistry &registry) const {
  registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                  linalg::LinalgDialect, affine::AffineDialect, scf::SCFDialect,
                  tensor::TensorDialect, bufferization::BufferizationDialect,
                  memref::MemRefDialect, hivm::HIVMDialect,
                  annotation::AnnotationDialect>();
}

void TritonToStructuredPass::populateTritonToStructuredCanonicalizationPatterns(
    RewritePatternSet &patterns) {
  // TODO enable this optimization after fixing the bisheng bug it causes in
  // current version
  // patterns.add<CannonicalizerConverter::CmpConverter>(patterns.getContext());
  patterns.add<CannonicalizerConverter::PromotePointerIterArgsPattern>(
      patterns.getContext());
  patterns.add<CannonicalizerConverter::SimplifyTensorIterArgsPattern>(
      patterns.getContext());
  // Add addptr splat->broadcast hoisting converter
  patterns.add<CannonicalizerConverter::AddPtrSplatConverter>(
      patterns.getContext());
  // Move loads before broadcasts when safe
  patterns.add<CannonicalizerConverter::LoadBroadcastConverter>(
      patterns.getContext());
}

void TritonToStructuredPass::populateTritonToStructuredPatterns(
    RewritePatternSet &patterns, bool optimizeDynamicOffset,
    bool enableMaskFallbackConversion) {
  patterns.add<MemOpConverter::LoadConverter>(patterns.getContext(),
                                              optimizeDynamicOffset,
                                              enableMaskFallbackConversion);
  patterns.add<MemOpConverter::StoreConverter>(patterns.getContext(),
                                               optimizeDynamicOffset,
                                               enableMaskFallbackConversion);
}

LogicalResult
TritonToStructuredPass::processSplatBinaryOperations(ModuleOp moduleOp) {
  mlir::RewritePatternSet patterns(&getContext());
  patterns.add<CannonicalizerConverter::SplatCmpConverter>(
      patterns.getContext());
  if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
    moduleOp.emitWarning("Splat binary op processing failed");
    return failure();
  }
  return success();
}

// A shifted broadcast projects row r to lanes with (phase + lane) / period
// equal to r. Pure pointwise operations commute with a shared projection.
// Keeping their operands compact avoids vector arithmetic on unaligned slices.
static bool sinkRowExpansion(triton::StoreOp store) {
  if (!store->hasAttr("tts.segmented"))
    return false;
  auto dst = dyn_cast<RankedTensorType>(store.getValue().getType());
  if (!dst || dst.getRank() != 1 || dst.getEncoding() || !dst.hasStaticShape() ||
      !isa<FloatType>(dst.getElementType()))
    return false;
  tensor::ExtractSliceOp pattern;
  ArrayRef<int64_t> tile;
  IRMapping mapping;
  SmallVector<Operation *> ops;
  llvm::SmallPtrSet<Operation *, 32> seen;
  auto match = [&](auto &&self, Value v) -> bool {
    auto *op = v.getDefiningOp();
    auto ty = dyn_cast<RankedTensorType>(v.getType());
    if (!op || op->getBlock() != store->getBlock() || !ty ||
        ty.getShape() != dst.getShape() || ty.getEncoding())
      return false;
    if (!seen.insert(op).second)
      return true;
    // Bound the backward walk. Validation finishes before any IR is emitted.
    if (seen.size() > 64)
      return false;
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
      auto flat = slice.getSource().getDefiningOp<tensor::CollapseShapeOp>();
      if (!flat || !flat->hasOneUse() || flat.getSrcType().getRank() != 2 ||
          slice.getStaticStrides().size() != 1 ||
          slice.getStaticStrides()[0] != 1)
        return false;
      auto broadcast = flat.getSrc().getDefiningOp<triton::BroadcastOp>();
      if (!broadcast || !broadcast->hasOneUse())
        return false;
      auto expand = broadcast.getSrc().getDefiningOp<triton::ExpandDimsOp>();
      if (!expand || expand.getAxis() != 1)
        return false;
      auto load = expand.getSrc().getDefiningOp<triton::LoadOp>();
      if (!load || !load->hasAttr("tts.segmented") || load.getIsVolatile())
        return false;
      auto shape = flat.getSrcType().getShape();
      if (shape[0] < 2 || shape[0] >= dst.getDimSize(0) || shape[1] < 2 ||
          cast<RankedTensorType>(load.getType()).getDimSize(0) != shape[0] ||
          (pattern && (shape != tile ||
                       !llvm::equal(slice.getMixedOffsets(),
                                    pattern.getMixedOffsets()))))
        return false;
      tile = shape;
      pattern = slice;
      mapping.map(v, load.getResult());
      return true;
    }
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto d = dyn_cast<DenseElementsAttr>(c.getValue());
      if (!d || !d.isSplat())
        return false;
    } else if (!isa<triton::SplatOp>(op)) {
      if (!isa<arith::ExtFOp, arith::TruncFOp, arith::AddFOp, arith::SubFOp,
               arith::MulFOp, arith::DivFOp, arith::CmpFOp, arith::SelectOp,
               math::ExpOp, math::RsqrtOp, math::FloorOp>(op) ||
          !isSpeculatable(op) || !isMemoryEffectFree(op))
        return false;
      for (auto x : op->getOperands())
        if (!self(self, x))
          return false;
    }
    ops.push_back(op);
    return true;
  };
  if (!match(match, store.getValue()) || !pattern || ops.empty())
    return false;
  // Do not duplicate arithmetic or an expansion used by another consumer.
  for (auto *op : seen)
    if (!isa<arith::ConstantOp, triton::SplatOp>(op))
      for (auto &use : op->getUses())
        if (&use != &store.getValueMutable() && !seen.contains(use.getOwner()))
          return false;
  OpBuilder b(store);
  for (auto *op : ops) {
    auto v = op->getResult(0);
    auto ty = RankedTensorType::get(
        {tile[0]}, cast<RankedTensorType>(v.getType()).getElementType());
    if (auto c = dyn_cast<arith::ConstantOp>(op)) {
      auto d = cast<DenseElementsAttr>(c.getValue());
      auto attr = DenseElementsAttr::get(ty, d.getSplatValue<Attribute>());
      mapping.map(v, b.create<arith::ConstantOp>(c.getLoc(), attr).getResult());
    } else {
      auto *copy = b.clone(*op, mapping);
      copy->getResult(0).setType(ty);
    }
  }
  auto loc = store.getLoc();
  Value rows = mapping.lookup(store.getValue());
  auto expanded = b.create<triton::ExpandDimsOp>(loc, rows, 1);
  auto broadcast = b.create<triton::BroadcastOp>(
      loc, RankedTensorType::get(tile, dst.getElementType()), expanded);
  auto flat = b.create<tensor::CollapseShapeOp>(
      loc, broadcast, ArrayRef<ReassociationIndices>{{0, 1}});
  auto result = b.create<tensor::ExtractSliceOp>(
      loc, flat, pattern.getMixedOffsets(), pattern.getMixedSizes(),
      pattern.getMixedStrides());
  store.getValueMutable().assign(result.getResult());
  return true;
}

// Preserve the fallback on partial rows before a reduction. Lowering the
// select to a narrow transfer into a pre-filled tile can overwrite part of
// its padding. Use the same contract as segmented loads for these lanes.
static void preserveReductionTail(arith::SelectOp op) {
  auto type = dyn_cast<RankedTensorType>(op.getType());
  if (!type || type.getRank() != 2 || type.getEncoding() ||
      !type.hasStaticShape() || !type.getElementType().isF32())
    return;
  auto br = op.getCondition().getDefiningOp<triton::BroadcastOp>();
  if (!br)
    return;
  auto expand = br.getSrc().getDefiningOp<triton::ExpandDimsOp>();
  if (!expand || expand.getAxis() != 0)
    return;
  auto cmp = expand.getSrc().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return;
  auto range = cmp.getLhs().getDefiningOp<triton::MakeRangeOp>();
  auto limit = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
  auto other = op.getFalseValue().getDefiningOp<arith::ConstantOp>();
  if (!range || range.getStart() != 0 || range.getEnd() != type.getDimSize(1) ||
      !limit || !other)
    return;
  auto upper = dyn_cast<DenseIntElementsAttr>(limit.getValue());
  auto fill = dyn_cast<DenseElementsAttr>(other.getValue());
  if (!upper || !upper.isSplat() || !fill || !fill.isSplat())
    return;
  int64_t n = upper.getSplatValue<APInt>().getSExtValue();
  int64_t width = type.getDimSize(1);
  // The transfer granularity is 32 bytes. Test the row size in elements.
  constexpr int64_t blockElements = 32 / sizeof(float);
  if (n <= 0 || n >= width || n % blockElements == 0 ||
      width % blockElements != 0 ||
      op->hasAttr("tts.preserve_lane_fallback"))
    return;
  Value product = op.getTrueValue();
  if (auto loop = product.getDefiningOp<scf::ForOp>()) {
    if (loop->getNumResults() != 1)
      return;
    product = loop.getBody()->getTerminator()->getOperand(0);
  }
  if (!product.getDefiningOp<triton::DotOp>() ||
      !llvm::any_of(op->getUsers(), [](Operation *user) {
        auto reduce = dyn_cast<triton::ReduceOp>(user);
        return reduce && reduce.getAxis() == 1;
      }))
    return;
  op->setAttr("tts.preserve_lane_fallback", UnitAttr::get(op.getContext()));
}

void TritonToStructuredPass::runOnOperation() {
  auto moduleOp = getOperation();
  ConversionTarget target(getContext());
  RewritePatternSet canonicalizerPatterns(&getContext());

  this->populateTritonToStructuredCanonicalizationPatterns(
      canonicalizerPatterns);
  if (failed(
          applyPatternsGreedily(moduleOp, std::move(canonicalizerPatterns)))) {
    moduleOp.emitWarning("Canonicalize failed");
  }

  // Index normalization can expose a rectangle while destroying the shared
  // coordinate syntax expected by the mixed-radix/clamp analysis. Retain an
  // independent candidate until both complete memory-lowering attempts finish.
  // This transaction changes only the compiler's choice, never runtime control
  // flow. It is deliberately a structural regression guard, not a latency model.
  OwningOpRef<ModuleOp> original;
  if (optimizeDynamicOffset)
    original = cast<ModuleOp>(moduleOp->clone());

  auto lowerMemory = [&](ModuleOp candidate) -> LogicalResult {
    RewritePatternSet memoryPatterns(&getContext());
    populateTritonToStructuredPatterns(memoryPatterns, optimizeDynamicOffset,
                                       enableMaskFallbackConversion);
    // Preserve the existing converter's non-fatal greedy-fixpoint behavior.
    // Some valid Off inputs retain their original access at this stage.
    if (failed(applyPatternsGreedily(candidate, std::move(memoryPatterns))))
      LLVM_DEBUG({ candidate->emitRemark("PtrAnalysis: rewrite MemOp failed"); });
    return success();
  };

  // Preserve a successful clamp/radix proof when normalization hides the
  // common coordinate. Plain tt.load is not synonymous with indirect memory:
  // the downstream pass can still recognize affine tensor pointers. Counting
  // all such operations would incorrectly discard ordinary block-local gains.
  // This guard therefore covers retained address clamps, not every raw access.
  auto hasAddressClamp = [](Operation *memory) {
    Value ptr = isa<triton::LoadOp>(memory)
                    ? cast<triton::LoadOp>(memory).getPtr()
                    : cast<triton::StoreOp>(memory).getPtr();
    SmallVector<Value> pending{ptr};
    llvm::SmallPtrSet<Operation *, 32> seen;
    unsigned budget = 256;
    while (!pending.empty()) {
      Operation *producer = pending.pop_back_val().getDefiningOp();
      if (!producer || !seen.insert(producer).second)
        continue;
      if (!budget--)
        return true; // A bounded conservative cost decision, never a proof.
      if (isa<arith::MinSIOp, arith::MaxSIOp>(producer))
        return true;
      if (producer->getNumRegions() || !isMemoryEffectFree(producer))
        continue;
      pending.append(producer->operand_begin(), producer->operand_end());
    }
    return false;
  };
  // Existing segmented/composite accesses retain their lowering contract and
  // explicit guarded fallback. Loads and stores are compared independently.
  // No hardware, model, tile size or timing result enters this decision.
  auto residualMemory = [&](ModuleOp candidate) {
    std::pair<uint64_t, uint64_t> counts{0, 0};
    candidate.walk([&](Operation *op) {
      if (!isa<triton::LoadOp, triton::StoreOp>(op) || !hasAddressClamp(op))
        return;
      if (op->hasAttr("tts.segmented") || op->hasAttr("tts.composite") ||
          op->hasAttr("tts.composite_fallback"))
        return;
      if (isa<triton::LoadOp>(op))
        ++counts.first;
      else if (isa<triton::StoreOp>(op))
        ++counts.second;
    });
    return counts;
  };

  // Count tensor div/rem still required by indirect addresses, including
  // explicit guarded fallbacks. The first component bounds the number of
  // potential indirect accesses; a tie prefers keeping them behind a guard.
  // Ordinary affine tt.load is deliberately not charged: the downstream
  // compiler can still lower it as a bulk transfer.
  auto hasTensorDivRem = [](Operation *memory) {
    Value ptr = isa<triton::LoadOp>(memory)
                    ? cast<triton::LoadOp>(memory).getPtr()
                    : cast<triton::StoreOp>(memory).getPtr();
    SmallVector<Value> pending{ptr};
    llvm::SmallPtrSet<Operation *, 32> seen;
    unsigned budget = 256;
    while (!pending.empty()) {
      Operation *producer = pending.pop_back_val().getDefiningOp();
      if (!producer || !seen.insert(producer).second)
        continue;
      if (!budget--)
        return true;
      if (isa<arith::DivSIOp, arith::RemSIOp, arith::DivUIOp,
              arith::RemUIOp>(producer) &&
          isa<RankedTensorType>(producer->getResult(0).getType()))
        return true;
      if (producer->getNumRegions() || !isMemoryEffectFree(producer))
        continue;
      pending.append(producer->operand_begin(), producer->operand_end());
    }
    return false;
  };
  auto indirectAccessCost = [&](ModuleOp candidate) {
    using Cost = std::pair<uint64_t, uint64_t>;
    std::pair<Cost, Cost> counts{{0, 0}, {0, 0}};
    candidate.walk([&](Operation *op) {
      if (!isa<triton::LoadOp, triton::StoreOp>(op) ||
          op->hasAttr("tts.segmented") || op->hasAttr("tts.composite") ||
          !hasTensorDivRem(op))
        return;
      Cost &cost = isa<triton::LoadOp>(op) ? counts.first : counts.second;
      ++cost.first;
      if (!op->hasAttr("tts.composite_fallback"))
        ++cost.second;
    });
    return counts;
  };

  if (original && failed(lowerMemory(*original))) {
    signalPassFailure();
    return;
  }
  if (optimizeDynamicOffset) {
    RewritePatternSet indexPatterns(&getContext());
    TritonToStructured::populateBlockIndexNormalizationPatterns(indexPatterns);
    if (failed(applyPatternsGreedily(moduleOp, std::move(indexPatterns)))) {
      signalPassFailure();
      return;
    }
  }
  if (failed(lowerMemory(moduleOp))) {
    signalPassFailure();
    return;
  }
  if (original) {
    auto prior = residualMemory(*original), normalized = residualMemory(moduleOp);
    auto priorIndirect = indirectAccessCost(*original);
    auto normalizedIndirect = indirectAccessCost(moduleOp);
    if (normalized.first > prior.first || normalized.second > prior.second ||
        normalizedIndirect.first > priorIndirect.first ||
        normalizedIndirect.second > priorIndirect.second)
      moduleOp.getBodyRegion().takeBody(original->getBodyRegion());
  }

  if (failed(processSplatBinaryOperations(moduleOp))) {
    moduleOp.emitWarning("Splat binary op processing failed");
  }

  PassManager pm(&getContext(), moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(runPipeline(pm, getOperation()))) {
    moduleOp->emitWarning("Canonicalize failed");
    return;
  }
  // CSE above makes equality of the offsets an SSA identity check.
  bool changed = false;
  moduleOp.walk([&](triton::StoreOp store) {
    changed |= sinkRowExpansion(store);
  });
  if (changed && failed(runPipeline(pm, getOperation()))) {
    signalPassFailure();
    return;
  }
  if (optimizeDynamicOffset)
    moduleOp.walk(preserveReductionTail);
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonToStructuredPass() {
  return std::make_unique<TritonToStructuredPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonToStructuredPass(bool enableMaskFallbackConversion,
                                     bool optimizeDynamicOffset) {
  return std::make_unique<TritonToStructuredPass>(enableMaskFallbackConversion,
                                                  optimizeDynamicOffset);
}
