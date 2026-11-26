// RUN: triton-opt %s --triton-to-linalg --canonicalize | FileCheck %s
// Masked load copies go directly to their final tensor regions. The third
// piece is rank reduced; the gaps remain undefined. No intermediate carrier
// buffer, assembly insert or initialization is needed.
// CHECK-LABEL: func.func @assemble(
// CHECK: %[[DEST:.*]] = memref.alloc() : memref<8x4xf32>
// CHECK-NOT: memref.alloc
// CHECK: memref.copy
// CHECK-NOT: tensor.insert_slice
// CHECK: memref.copy
// CHECK-NOT: tensor.insert_slice
// CHECK: memref.copy
// CHECK-NOT: tensor.insert_slice
// CHECK: bufferization.to_tensor %[[DEST]]
// CHECK: return
module {
  func.func @assemble(%input: memref<8x4xf32>, %edge: memref<4xf32>) -> tensor<8x4xf32> {
    %empty = tensor.empty() {tts.composite_assembly} : tensor<8x4xf32>
    %a = memref.alloc() : memref<6x4xf32>
    %s0 = memref.subview %input[0, 0] [3, 4] [1, 1] : memref<8x4xf32> to memref<3x4xf32, strided<[4, 1]>>
    %d0 = memref.subview %a[0, 0] [3, 4] [1, 1] : memref<6x4xf32> to memref<3x4xf32, strided<[4, 1]>>
    memref.copy %s0, %d0 : memref<3x4xf32, strided<[4, 1]>> to memref<3x4xf32, strided<[4, 1]>>
    %t0 = bufferization.to_tensor %a restrict writable : memref<6x4xf32> to tensor<6x4xf32>
    %p0 = tensor.extract_slice %t0[0, 0] [3, 4] [1, 1] : tensor<6x4xf32> to tensor<3x4xf32>
    %v0 = tensor.insert_slice %p0 into %empty[0, 0] [3, 4] [1, 1] : tensor<3x4xf32> into tensor<8x4xf32>
    %b = memref.alloc() : memref<5x4xf32>
    %s1 = memref.subview %input[4, 0] [3, 4] [1, 1] : memref<8x4xf32> to memref<3x4xf32, strided<[4, 1], offset: 16>>
    %d1 = memref.subview %b[1, 0] [3, 4] [1, 1] : memref<5x4xf32> to memref<3x4xf32, strided<[4, 1], offset: 4>>
    memref.copy %s1, %d1 : memref<3x4xf32, strided<[4, 1], offset: 16>> to memref<3x4xf32, strided<[4, 1], offset: 4>>
    %t1 = bufferization.to_tensor %b restrict writable : memref<5x4xf32> to tensor<5x4xf32>
    %p1 = tensor.extract_slice %t1[1, 0] [3, 4] [1, 1] : tensor<5x4xf32> to tensor<3x4xf32>
    %v1 = tensor.insert_slice %p1 into %v0[4, 0] [3, 4] [1, 1] : tensor<3x4xf32> into tensor<8x4xf32>
    %c = memref.alloc() : memref<4xf32>
    %s2 = memref.subview %edge[1] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 1>>
    %d2 = memref.subview %c[1] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 1>>
    memref.copy %s2, %d2 : memref<2xf32, strided<[1], offset: 1>> to memref<2xf32, strided<[1], offset: 1>>
    %t2 = bufferization.to_tensor %c restrict writable : memref<4xf32> to tensor<4xf32>
    %p2 = tensor.extract_slice %t2[1] [2] [1] : tensor<4xf32> to tensor<2xf32>
    %v2 = tensor.insert_slice %p2 into %v1[6, 1] [1, 2] [1, 1] : tensor<2xf32> into tensor<8x4xf32>
    return %v2 : tensor<8x4xf32>
  }

  // An observable use of the original carrier prevents forwarding.
  // CHECK-LABEL: func.func @carrier_observed(
  // CHECK: memref.alloc() : memref<4xf32>
  // CHECK: memref.copy
  // CHECK: memref.load
  // CHECK: tensor.insert_slice
  // CHECK: return
  func.func @carrier_observed(%input: memref<4xf32>) -> (tensor<8xf32>, f32) {
    %c0 = arith.constant 0 : index
    %empty = tensor.empty() {tts.composite_assembly} : tensor<8xf32>
    %a = memref.alloc() : memref<4xf32>
    memref.copy %input, %a : memref<4xf32> to memref<4xf32>
    %observed = memref.load %a[%c0] : memref<4xf32>
    %t = bufferization.to_tensor %a restrict writable : memref<4xf32> to tensor<4xf32>
    %p = tensor.extract_slice %t[0] [3] [1] : tensor<4xf32> to tensor<3xf32>
    %out = tensor.insert_slice %p into %empty[2] [3] [1] : tensor<3xf32> into tensor<8xf32>
    return %out, %observed : tensor<8xf32>, f32
  }

  // Existing unmarked assembly is unaffected by the new optimization.
  // CHECK-LABEL: func.func @unmarked(
  // CHECK: memref.alloc() : memref<4xf32>
  // CHECK: memref.copy
  // CHECK: tensor.insert_slice
  // CHECK: return
  func.func @unmarked(%input: memref<4xf32>) -> tensor<8xf32> {
    %empty = tensor.empty() : tensor<8xf32>
    %a = memref.alloc() : memref<4xf32>
    memref.copy %input, %a : memref<4xf32> to memref<4xf32>
    %t = bufferization.to_tensor %a restrict writable : memref<4xf32> to tensor<4xf32>
    %p = tensor.extract_slice %t[0] [3] [1] : tensor<4xf32> to tensor<3xf32>
    %out = tensor.insert_slice %p into %empty[2] [3] [1] : tensor<3xf32> into tensor<8xf32>
    return %out : tensor<8xf32>
  }
}
