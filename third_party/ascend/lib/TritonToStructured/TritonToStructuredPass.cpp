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
void populateCompositeAccessPatterns(RewritePatternSet &, bool);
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
    if (enableCompositeIndexLinearization) {
      RewritePatternSet compositePatterns(&getContext());
      TritonToStructured::populateCompositeAccessPatterns(
          compositePatterns, optimizeDynamicOffset);
      if (failed(applyPatternsGreedily(candidate, std::move(compositePatterns))))
        return failure();
    }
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
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonToStructuredPass() {
  return std::make_unique<TritonToStructuredPass>();
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createTritonToStructuredPass(bool enableMaskFallbackConversion,
                                     bool optimizeDynamicOffset,
                                     bool enableCompositeIndexLinearization) {
  return std::make_unique<TritonToStructuredPass>(enableMaskFallbackConversion,
                                                  optimizeDynamicOffset,
                                                  enableCompositeIndexLinearization);
}
