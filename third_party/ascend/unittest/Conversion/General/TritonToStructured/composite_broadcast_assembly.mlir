// RUN: triton-opt %s --triton-to-linalg --canonicalize | FileCheck %s
// The only expanded body is the valid destination slice, with no fixed-size
// temporary body followed by a copy. Empty rows leave the destination intact.
// CHECK-LABEL: func.func @broadcast_body(
// CHECK: scf.if {{.*}} -> (tensor<1024xi64>)
// CHECK: memref.subview {{.*}} : memref<7xi64> to memref<?xi64
// CHECK: memref.reinterpret_cast {{.*}} to offset: [{{.*}}], sizes: [{{.*}}, 130], strides: [130, 1]
// CHECK: linalg.broadcast ins({{.*}} : memref<?xi64{{.*}}) outs({{.*}} : memref<?x130xi64{{.*}})
// CHECK: scf.yield {{.*}} : tensor<1024xi64>
// CHECK: } else {
// CHECK: scf.yield {{.*}} : tensor<1024xi64>
// CHECK: return
module {
  func.func @broadcast_body(%input: tensor<7xi64>, %rows: index, %head: index) -> tensor<1024xi64> {
    %init = tensor.empty() : tensor<1024xi64>
    %other = arith.constant -17 : i64
    %dest = linalg.fill ins(%other : i64) outs(%init : tensor<1024xi64>) -> tensor<1024xi64>
    %c0 = arith.constant 0 : index
    %c130 = arith.constant 130 : index
    %size = arith.muli %rows, %c130 : index
    %active = arith.cmpi sgt, %rows, %c0 : index
    %body = scf.if %active -> tensor<7x130xi64> {
      %empty = tensor.empty() : tensor<7x130xi64>
      %value = linalg.broadcast ins(%input : tensor<7xi64>) outs(%empty : tensor<7x130xi64>) dimensions = [1]
      scf.yield %value : tensor<7x130xi64>
    } else {
      %empty = tensor.empty() : tensor<7x130xi64>
      scf.yield %empty : tensor<7x130xi64>
    }
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x130xi64> into tensor<910xi64>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<910xi64> to tensor<?xi64>
    %out = tensor.insert_slice %part into %dest[%head] [%size] [1] {tts.composite_piece} : tensor<?xi64> into tensor<1024xi64>
    return %out : tensor<1024xi64>
  }
}
