// RUN: triton-opt %s --triton-to-linalg --canonicalize | FileCheck %s
// A single tensor SSA use is not an ownership proof. External tensor/buffer
// roots are preserved; a private assembly retains every false-branch effect.
// CHECK-LABEL: func.func @external_tensor(
// CHECK-NOT: memref.reinterpret_cast
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x130xi64>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @external_buffer(
// CHECK-NOT: memref.reinterpret_cast
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x130xi64>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @private_with_false_effect(
// CHECK: bufferization.to_buffer {{.*}} read_only
// CHECK: memref.reinterpret_cast
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : memref<?x130xi64
// CHECK: } else {
// CHECK: func.call @observe()
// CHECK: tensor.insert_slice
// CHECK: return
module {
  func.func private @observe()
  func.func @external_tensor(%input: tensor<7xi64>, %dest: tensor<1024xi64>, %rows: index, %head: index) -> tensor<1024xi64> {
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
  func.func @external_buffer(%input: tensor<7xi64>, %buffer: memref<1024xi64>, %rows: index, %head: index) -> tensor<1024xi64> {
    %dest = bufferization.to_tensor %buffer restrict writable : memref<1024xi64> to tensor<1024xi64>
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
  func.func @private_with_false_effect(%input: tensor<7xi64>, %rows: index, %head: index) -> tensor<1024xi64> {
    %dest = tensor.empty() : tensor<1024xi64>
    %c0 = arith.constant 0 : index
    %c130 = arith.constant 130 : index
    %size = arith.muli %rows, %c130 : index
    %active = arith.cmpi sgt, %rows, %c0 : index
    %body = scf.if %active -> tensor<7x130xi64> {
      %empty = tensor.empty() : tensor<7x130xi64>
      %value = linalg.broadcast ins(%input : tensor<7xi64>) outs(%empty : tensor<7x130xi64>) dimensions = [1]
      scf.yield %value : tensor<7x130xi64>
    } else {
      func.call @observe() : () -> ()
      %empty = tensor.empty() : tensor<7x130xi64>
      scf.yield %empty : tensor<7x130xi64>
    }
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x130xi64> into tensor<910xi64>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<910xi64> to tensor<?xi64>
    %out = tensor.insert_slice %part into %dest[%head] [%size] [1] {tts.composite_piece} : tensor<?xi64> into tensor<1024xi64>
    return %out : tensor<1024xi64>
  }
}
