// RUN: triton-opt %s --triton-to-linalg --canonicalize | FileCheck %s
// An unproved carrier count gets a scalar bound and the complete old branch
// in its fallback. A clamped count is proved without an extra guard. Neither
// proof relies on the particular tile dimensions or on an annotation fact.
// CHECK-LABEL: func.func @unknown_count(
// CHECK: arith.cmpi sle, {{.*}}, %c4
// CHECK: arith.andi
// CHECK: scf.if {{.*}} -> (tensor<16xi64>)
// CHECK: memref.reinterpret_cast
// CHECK: } else {
// CHECK: scf.if {{.*}} -> (tensor<4x3xi64>)
// CHECK: func.call @effect()
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @bounded_count_constant_initializer(
// CHECK: arith.minsi
// CHECK-NOT: arith.muli
// CHECK: arith.cmpi sgt
// CHECK-NOT: arith.andi
// CHECK: scf.if {{.*}} -> (tensor<16xi64>)
// CHECK: memref.reinterpret_cast
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : memref<?x3xi64
// CHECK: return {{.*}}, {{.*}} : tensor<16xi64>, tensor<16xi64>
module {
  func.func private @effect()
  func.func @unknown_count(%input: tensor<4xi64>, %rows: index) -> tensor<16xi64> {
    %dest = tensor.empty() : tensor<16xi64>
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %size = arith.muli %rows, %c3 : index
    %active = arith.cmpi sgt, %rows, %c0 : index
    %body = scf.if %active -> tensor<4x3xi64> {
      func.call @effect() : () -> ()
      %empty = tensor.empty() : tensor<4x3xi64>
      %value = linalg.broadcast ins(%input : tensor<4xi64>) outs(%empty : tensor<4x3xi64>) dimensions = [1]
      scf.yield %value : tensor<4x3xi64>
    } else {
      %empty = tensor.empty() : tensor<4x3xi64>
      scf.yield %empty : tensor<4x3xi64>
    }
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<4x3xi64> into tensor<12xi64>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<12xi64> to tensor<?xi64>
    %out = tensor.insert_slice %part into %dest[1] [%size] [1] {tts.composite_piece} : tensor<?xi64> into tensor<16xi64>
    return %out : tensor<16xi64>
  }
  func.func @bounded_count_constant_initializer(%input: tensor<4xi64>, %count: index) -> (tensor<16xi64>, tensor<16xi64>) {
    %initial = arith.constant dense<-17> : tensor<16xi64>
    %prefix = arith.constant dense<31> : tensor<1xi64>
    %dest = tensor.insert_slice %prefix into %initial[0] [1] [1] : tensor<1xi64> into tensor<16xi64>
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %nonnegative = arith.maxsi %count, %c0 : index
    %rows = arith.minsi %nonnegative, %c4 : index
    %size = arith.muli %rows, %c3 : index
    %active = arith.cmpi sgt, %rows, %c0 : index
    %body = scf.if %active -> tensor<4x3xi64> {
      %empty = tensor.empty() : tensor<4x3xi64>
      %value = linalg.broadcast ins(%input : tensor<4xi64>) outs(%empty : tensor<4x3xi64>) dimensions = [1]
      scf.yield %value : tensor<4x3xi64>
    } else {
      %empty = tensor.empty() : tensor<4x3xi64>
      scf.yield %empty : tensor<4x3xi64>
    }
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<4x3xi64> into tensor<12xi64>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<12xi64> to tensor<?xi64>
    %out = tensor.insert_slice %part into %dest[1] [%size] [1] {tts.composite_piece} : tensor<?xi64> into tensor<16xi64>
    return %out, %initial : tensor<16xi64>, tensor<16xi64>
  }
}
