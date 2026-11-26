// RUN: triton-opt %s --triton-to-linalg --canonicalize | FileCheck %s
// Only bounded prefixes of new composite assemblies may write directly.
// CHECK-LABEL: func.func @direct_body(
// CHECK: scf.if
// CHECK: bufferization.to_buffer {{.*}} read_only
// CHECK: memref.subview
// CHECK: memref.reinterpret_cast {{.*}} sizes: [{{.*}}, 5], strides: [5, 1]
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : memref<?x5xf32
// CHECK-NOT: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @direct_endpoint(
// CHECK-NOT: tensor.extract {{.*}}[
// CHECK: scf.if
// CHECK: tensor.extract {{.*}}[
// CHECK: memref.subview
// CHECK: linalg.fill {{.*}} outs({{.*}} : memref<?xf32
// CHECK-NOT: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @direct_chain(
// CHECK-NOT: bufferization.to_tensor
// CHECK: %[[DEST:.*]] = bufferization.to_buffer
// CHECK-NOT: bufferization.to_buffer
// CHECK: scf.if
// CHECK: memref.subview %[[DEST]]
// CHECK: linalg.fill {{.*}} outs({{.*}} : memref<?xf32
// CHECK-NOT: bufferization.to_tensor
// CHECK-NOT: bufferization.to_buffer
// CHECK: scf.if
// CHECK: bufferization.to_buffer {{.*}} read_only
// CHECK-NOT: bufferization.to_buffer
// CHECK: memref.reinterpret_cast %[[DEST]]
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : memref<?x7xf32
// CHECK-NOT: bufferization.to_tensor
// CHECK-NOT: bufferization.to_buffer
// CHECK: scf.if
// CHECK: memref.subview %[[DEST]]
// CHECK: linalg.fill {{.*}} outs({{.*}} : memref<?xf32
// CHECK-NOT: bufferization.to_buffer
// CHECK: bufferization.to_tensor %[[DEST]] restrict writable
// CHECK-NOT: bufferization.to_tensor
// CHECK-NOT: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @unmarked(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.fill {{.*}} outs({{.*}} : tensor<19xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @external_destination(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.fill {{.*}} outs({{.*}} : tensor<19xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @observed_destination(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.fill {{.*}} outs({{.*}} : tensor<19xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @unproved_rows(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x5xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @nonzero_source_offset(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x5xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @endpoint_after_mutation(
// CHECK-NOT: bufferization.to_buffer
// CHECK: tensor.extract
// CHECK: memref.store
// CHECK: linalg.fill {{.*}} outs({{.*}} : tensor<19xf32>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @marked_private_root(
// CHECK: scf.if
// CHECK: linalg.fill {{.*}} outs({{.*}} : memref<?xf32
// CHECK-NOT: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @unsupported_chain_piece(
// CHECK-NOT: bufferization.to_buffer
// CHECK: tensor.insert_slice
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @bf16_restoration_compatibility(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x5xbf16>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @integer_restoration_compatibility(
// CHECK-NOT: bufferization.to_buffer
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : tensor<7x5xi64>)
// CHECK: tensor.insert_slice
// CHECK: return
// CHECK-LABEL: func.func @direct_f16_body(
// CHECK: bufferization.to_buffer
// CHECK: scf.if
// CHECK: linalg.broadcast {{.*}} outs({{.*}} : memref<?x5xf16
// CHECK-NOT: tensor.insert_slice
// CHECK: return
module {
  func.func @direct_body(%input: tensor<7xf32>, %n: index, %offset: index) -> tensor<64xf32> {
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c7 = arith.constant 7 : index
    %lower = arith.maxsi %n, %c0 : index
    %rows = arith.minsi %lower, %c7 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<64xf32>
    %empty = tensor.empty() : tensor<7x5xf32>
    %body = linalg.broadcast ins(%input : tensor<7xf32>) outs(%empty : tensor<7x5xf32>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xf32> into tensor<35xf32>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<35xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[%offset] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    return %out : tensor<64xf32>
  }
  func.func @direct_endpoint(%read: tensor<5xf32>, %n: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %value = tensor.extract %read[%c0] : tensor<5xf32>
    %dest = tensor.empty() {tts.composite_assembly} : tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @direct_chain(%read: tensor<5xf32>, %n: index, %r: index, %t: index) -> tensor<64xf32> {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c7 = arith.constant 7 : index
    %c13 = arith.constant 13 : index
    %c17 = arith.constant 17 : index
    %headLower = arith.maxsi %n, %c0 : index
    %head = arith.minsi %headLower, %c13 : index
    %rowLower = arith.maxsi %r, %c0 : index
    %rows = arith.minsi %rowLower, %c3 : index
    %bodySize = arith.muli %rows, %c7 : index
    %tailLower = arith.maxsi %t, %c0 : index
    %tail = arith.minsi %tailLower, %c17 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<64xf32>
    %edgeEmpty = tensor.empty() : tensor<64xf32>
    %first = tensor.extract %read[%c0] : tensor<5xf32>
    %headFull = linalg.fill ins(%first : f32) outs(%edgeEmpty : tensor<64xf32>) -> tensor<64xf32>
    %headPart = tensor.extract_slice %headFull[0] [%head] [1] : tensor<64xf32> to tensor<?xf32>
    %withHead = tensor.insert_slice %headPart into %dest[0] [%head] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    %middle = tensor.extract_slice %read[1] [3] [1] : tensor<5xf32> to tensor<3xf32>
    %bodyEmpty = tensor.empty() : tensor<3x7xf32>
    %body = linalg.broadcast ins(%middle : tensor<3xf32>) outs(%bodyEmpty : tensor<3x7xf32>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<3x7xf32> into tensor<21xf32>
    %bodyPart = tensor.extract_slice %flat[0] [%bodySize] [1] : tensor<21xf32> to tensor<?xf32>
    %withBody = tensor.insert_slice %bodyPart into %withHead[13] [%bodySize] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    %last = tensor.extract %read[%c4] : tensor<5xf32>
    %tailFull = linalg.fill ins(%last : f32) outs(%edgeEmpty : tensor<64xf32>) -> tensor<64xf32>
    %tailPart = tensor.extract_slice %tailFull[0] [%tail] [1] : tensor<64xf32> to tensor<?xf32>
    %out = tensor.insert_slice %tailPart into %withBody[34] [%tail] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    return %out : tensor<64xf32>
  }
  func.func @unmarked(%value: f32, %n: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %dest = tensor.empty() : tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @external_destination(%dest: tensor<19xf32>, %value: f32, %n: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @observed_destination(%value: f32, %other: f32, %n: index) -> (tensor<19xf32>, tensor<19xf32>) {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %init = tensor.empty() : tensor<19xf32>
    %dest = linalg.fill ins(%other : f32) outs(%init : tensor<19xf32>) -> tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    return %out, %dest : tensor<19xf32>, tensor<19xf32>
  }
  func.func @unproved_rows(%input: tensor<7xf32>, %rows: index) -> tensor<64xf32> {
    %c5 = arith.constant 5 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() : tensor<64xf32>
    %empty = tensor.empty() : tensor<7x5xf32>
    %body = linalg.broadcast ins(%input : tensor<7xf32>) outs(%empty : tensor<7x5xf32>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xf32> into tensor<35xf32>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<35xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    return %out : tensor<64xf32>
  }
  func.func @nonzero_source_offset(%input: tensor<7xf32>, %n: index) -> tensor<64xf32> {
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %lower = arith.maxsi %n, %c0 : index
    %rows = arith.minsi %lower, %c6 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() : tensor<64xf32>
    %empty = tensor.empty() : tensor<7x5xf32>
    %body = linalg.broadcast ins(%input : tensor<7xf32>) outs(%empty : tensor<7x5xf32>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xf32> into tensor<35xf32>
    %part = tensor.extract_slice %flat[1] [%size] [1] : tensor<35xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<64xf32>
    return %out : tensor<64xf32>
  }
  func.func @endpoint_after_mutation(%buffer: memref<5xf32>, %value: f32, %n: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %read = bufferization.to_tensor %buffer restrict writable : memref<5xf32> to tensor<5xf32>
    %old = tensor.extract %read[%c0] : tensor<5xf32>
    memref.store %value, %buffer[%c0] : memref<5xf32>
    %dest = tensor.empty() {tts.composite_assembly} : tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%old : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @marked_private_root(%value: f32, %n: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c19 = arith.constant 19 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c19 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @unsupported_chain_piece(%read: tensor<5xf32>, %value: f32, %n: index, %m: index) -> tensor<19xf32> {
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c5 = arith.constant 5 : index
    %lower = arith.maxsi %n, %c0 : index
    %size = arith.minsi %lower, %c5 : index
    %bodyLower = arith.maxsi %m, %c0 : index
    %bodySize = arith.minsi %bodyLower, %c3 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<19xf32>
    %empty = tensor.empty() : tensor<19xf32>
    %full = linalg.fill ins(%value : f32) outs(%empty : tensor<19xf32>) -> tensor<19xf32>
    %part = tensor.extract_slice %full[0] [%size] [1] : tensor<19xf32> to tensor<?xf32>
    %withHead = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    %body = tensor.extract_slice %read[1] [%bodySize] [1] : tensor<5xf32> to tensor<?xf32>
    %out = tensor.insert_slice %body into %withHead[5] [%bodySize] [1] {tts.composite_piece} : tensor<?xf32> into tensor<19xf32>
    return %out : tensor<19xf32>
  }
  func.func @bf16_restoration_compatibility(%input: tensor<7xbf16>, %n: index) -> tensor<64xbf16> {
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c7 = arith.constant 7 : index
    %lower = arith.maxsi %n, %c0 : index
    %rows = arith.minsi %lower, %c7 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<64xbf16>
    %empty = tensor.empty() : tensor<7x5xbf16>
    %body = linalg.broadcast ins(%input : tensor<7xbf16>) outs(%empty : tensor<7x5xbf16>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xbf16> into tensor<35xbf16>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<35xbf16> to tensor<?xbf16>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xbf16> into tensor<64xbf16>
    return %out : tensor<64xbf16>
  }
  func.func @integer_restoration_compatibility(%input: tensor<7xi64>, %n: index) -> tensor<64xi64> {
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c7 = arith.constant 7 : index
    %lower = arith.maxsi %n, %c0 : index
    %rows = arith.minsi %lower, %c7 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<64xi64>
    %empty = tensor.empty() : tensor<7x5xi64>
    %body = linalg.broadcast ins(%input : tensor<7xi64>) outs(%empty : tensor<7x5xi64>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xi64> into tensor<35xi64>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<35xi64> to tensor<?xi64>
    %out = tensor.insert_slice %part into %dest[0] [%size] [1] {tts.composite_piece} : tensor<?xi64> into tensor<64xi64>
    return %out : tensor<64xi64>
  }
  func.func @direct_f16_body(%input: tensor<7xf16>, %n: index, %offset: index) -> tensor<64xf16> {
    %c0 = arith.constant 0 : index
    %c5 = arith.constant 5 : index
    %c7 = arith.constant 7 : index
    %lower = arith.maxsi %n, %c0 : index
    %rows = arith.minsi %lower, %c7 : index
    %size = arith.muli %rows, %c5 : index
    %dest = tensor.empty() {tts.composite_assembly} : tensor<64xf16>
    %empty = tensor.empty() : tensor<7x5xf16>
    %body = linalg.broadcast ins(%input : tensor<7xf16>) outs(%empty : tensor<7x5xf16>) dimensions = [1]
    %flat = tensor.collapse_shape %body [[0, 1]] : tensor<7x5xf16> into tensor<35xf16>
    %part = tensor.extract_slice %flat[0] [%size] [1] : tensor<35xf16> to tensor<?xf16>
    %out = tensor.insert_slice %part into %dest[%offset] [%size] [1] {tts.composite_piece} : tensor<?xf16> into tensor<64xf16>
    return %out : tensor<64xf16>
  }
}
