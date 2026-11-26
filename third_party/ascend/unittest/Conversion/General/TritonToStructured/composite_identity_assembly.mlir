// RUN: triton-opt %s --triton-to-linalg | FileCheck %s

// The complete result is returned, so previously unspecified lanes can be
// observed. Every source lane here is copy-defined; using it is a refinement.
// CHECK-LABEL: func.func @dynamic_slice
// CHECK: scf.if
// CHECK: linalg.broadcast
// CHECK-NOT: tensor.insert_slice
// CHECK: return
func.func @dynamic_slice(%src: memref<4x3xf32>, %off: index, %len: index,
                         %active: i1) -> tensor<8x3xf32> {
  %shape = arith.constant dense<[8, 3]> : tensor<2xi64>
  %r = scf.if %active -> (tensor<8x3xf32>) {
    %a = memref.alloc() : memref<4x3xf32>
    memref.copy %src, %a : memref<4x3xf32> to memref<4x3xf32>
    %t = bufferization.to_tensor %a restrict writable : memref<4x3xf32> to tensor<4x3xf32>
    %b = tensor.empty() : tensor<2x4x3xf32>
    %v = linalg.broadcast ins(%t : tensor<4x3xf32>) outs(%b : tensor<2x4x3xf32>) dimensions = [0]
    %v2 = tensor.reshape %v(%shape) : (tensor<2x4x3xf32>, tensor<2xi64>) -> tensor<8x3xf32>
    %e = tensor.empty() : tensor<8x3xf32>
    %s = tensor.extract_slice %v2[%off, 0] [%len, 3] [1, 1] : tensor<8x3xf32> to tensor<?x3xf32>
    %i = tensor.insert_slice %s into %e[%off, 0] [%len, 3] [1, 1] : tensor<?x3xf32> into tensor<8x3xf32>
    scf.yield %i : tensor<8x3xf32>
  } else {
    %z = arith.constant dense<0.0> : tensor<8x3xf32>
    scf.yield %z : tensor<8x3xf32>
  } {tts.composite_guard}
  return %r : tensor<8x3xf32>
}

// CHECK-LABEL: func.func @unmarked
// CHECK: tensor.insert_slice
func.func @unmarked(%n: index) -> tensor<8x3xf32> {
  %v = arith.constant dense<7.0> : tensor<8x3xf32>
  %e = tensor.empty() : tensor<8x3xf32>
  %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<8x3xf32> to tensor<?x3xf32>
  %i = tensor.insert_slice %s into %e[0, 0] [%n, 3] [1, 1] : tensor<?x3xf32> into tensor<8x3xf32>
  return %i : tensor<8x3xf32>
}

// CHECK-LABEL: func.func @empty_also_observed
// CHECK: tensor.insert_slice
func.func @empty_also_observed(%n: index) -> (tensor<8x3xf32>, tensor<8x3xf32>) {
  %v = arith.constant dense<7.0> : tensor<8x3xf32>
  %e = tensor.empty() : tensor<8x3xf32>
  %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<8x3xf32> to tensor<?x3xf32>
  %i = tensor.insert_slice %s into %e[0, 0] [%n, 3] [1, 1] {tts.composite_piece} : tensor<?x3xf32> into tensor<8x3xf32>
  return %i, %e : tensor<8x3xf32>, tensor<8x3xf32>
}

// CHECK-LABEL: func.func @different_coordinates
// CHECK: tensor.insert_slice
func.func @different_coordinates(%n: index) -> tensor<8x3xf32> {
  %v = arith.constant dense<7.0> : tensor<8x3xf32>
  %e = tensor.empty() : tensor<8x3xf32>
  %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<8x3xf32> to tensor<?x3xf32>
  %i = tensor.insert_slice %s into %e[1, 0] [%n, 3] [1, 1] {tts.composite_piece} : tensor<?x3xf32> into tensor<8x3xf32>
  return %i : tensor<8x3xf32>
}

// Equal dynamic tensor types do not imply equal runtime shapes.
// CHECK-LABEL: func.func @dynamic_overall_shape
// CHECK: tensor.insert_slice
func.func @dynamic_overall_shape(%v: tensor<?x3xf32>, %dest_rows: index,
                                 %n: index) -> tensor<?x3xf32> {
  %e = tensor.empty(%dest_rows) : tensor<?x3xf32>
  %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<?x3xf32> to tensor<?x3xf32>
  %i = tensor.insert_slice %s into %e[0, 0] [%n, 3] [1, 1] {tts.composite_piece} : tensor<?x3xf32> into tensor<?x3xf32>
  return %i : tensor<?x3xf32>
}

// An unknown arithmetic source may contain unobserved poison; do not extend it.
// CHECK-LABEL: func.func @unknown_value_source
// CHECK: tensor.insert_slice
func.func @unknown_value_source(%a: tensor<8x3xi32>, %b: tensor<8x3xi32>,
                                %n: index) -> tensor<8x3xi32> {
  %v = arith.addi %a, %b overflow<nsw> : tensor<8x3xi32>
  %e = tensor.empty() : tensor<8x3xi32>
  %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<8x3xi32> to tensor<?x3xi32>
  %i = tensor.insert_slice %s into %e[0, 0] [%n, 3] [1, 1] {tts.composite_piece} : tensor<?x3xi32> into tensor<8x3xi32>
  return %i : tensor<8x3xi32>
}

// CHECK-LABEL: func.func @fallback_unchanged
// CHECK: else
// CHECK: tensor.insert_slice
func.func @fallback_unchanged(%active: i1, %n: index) -> tensor<8x3xf32> {
  %v = arith.constant dense<7.0> : tensor<8x3xf32>
  %r = scf.if %active -> (tensor<8x3xf32>) {
    scf.yield %v : tensor<8x3xf32>
  } else {
    %e = tensor.empty() : tensor<8x3xf32>
    %s = tensor.extract_slice %v[0, 0] [%n, 3] [1, 1] : tensor<8x3xf32> to tensor<?x3xf32>
    %i = tensor.insert_slice %s into %e[0, 0] [%n, 3] [1, 1] : tensor<?x3xf32> into tensor<8x3xf32>
    scf.yield %i : tensor<8x3xf32>
  } {tts.composite_guard}
  return %r : tensor<8x3xf32>
}

func.func private @effect()
func.func private @consume(tensor<4x3xf32>) -> tensor<4x3xf32>
// CHECK-LABEL: func.func @fallback_fill
// CHECK-NOT: linalg.fill
// CHECK: scf.if
// CHECK: else
// CHECK: linalg.fill
// CHECK: call @effect
func.func @fallback_fill(%active: i1, %other: f32, %good: tensor<4x3xf32>) -> tensor<4x3xf32> {
  %e = tensor.empty() : tensor<4x3xf32>
  %f = linalg.fill ins(%other : f32) outs(%e : tensor<4x3xf32>) -> tensor<4x3xf32>
  %r = scf.if %active -> (tensor<4x3xf32>) {
    scf.yield %good : tensor<4x3xf32>
  } else {
    func.call @effect() : () -> ()
    %used = func.call @consume(%f) : (tensor<4x3xf32>) -> tensor<4x3xf32>
    scf.yield %used : tensor<4x3xf32>
  } {tts.composite_guard}
  return %r : tensor<4x3xf32>
}

// CHECK-LABEL: func.func @shared_fill
// CHECK: linalg.fill
// CHECK: scf.if
func.func @shared_fill(%active: i1, %other: f32, %good: tensor<4x3xf32>) -> (tensor<4x3xf32>, tensor<4x3xf32>) {
  %e = tensor.empty() : tensor<4x3xf32>
  %f = linalg.fill ins(%other : f32) outs(%e : tensor<4x3xf32>) -> tensor<4x3xf32>
  %r = scf.if %active -> (tensor<4x3xf32>) {
    scf.yield %good : tensor<4x3xf32>
  } else {
    %used = func.call @consume(%f) : (tensor<4x3xf32>) -> tensor<4x3xf32>
    scf.yield %used : tensor<4x3xf32>
  } {tts.composite_guard}
  return %r, %f : tensor<4x3xf32>, tensor<4x3xf32>
}
