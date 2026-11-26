// RUN: triton-opt %s --triton-to-structured="optimize-dynamic-offset=true enable-composite-index-linearization=true" --canonicalize | FileCheck %s
// A reversed inner digit needs a negative-stride view. The current downstream
// backend rejects some of those views; retain the original indirect access.
// CHECK-LABEL: tt.func public @negative_hierarchical_stride(
// CHECK-NOT: tts.composite
// CHECK: arith.remsi
// CHECK-NOT: tts.composite
// CHECK: tt.load
// CHECK-NOT: tts.composite
// CHECK: tt.store
// CHECK-NOT: tts.composite
// CHECK: tt.return
module { tt.func public @negative_hierarchical_stride(%p: !tt.ptr<f32>, %length: i64, %out: !tt.ptr<f32>) {
%shift = arith.constant 260 : i64
%r32 = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
%r = arith.extsi %r32 : tensor<1024xi32> to tensor<1024xi64>
%s = tt.splat %shift : i64 -> tensor<1024xi64>
%x = arith.addi %s, %r : tensor<1024xi64>
%f = arith.constant dense<65> : tensor<1024xi64>
%period = arith.constant dense<2> : tensor<1024xi64>
%fp = arith.constant dense<130> : tensor<1024xi64>
%q = arith.constant dense<9> : tensor<1024xi64>
%fpq = arith.constant dense<1170> : tensor<1024xi64>
%pitch = arith.constant dense<31> : tensor<1024xi64>
%lo = arith.remsi %x, %f : tensor<1024xi64>
%bias = arith.constant dense<64> : tensor<1024xi64>
%rev = arith.subi %bias, %lo : tensor<1024xi64>
%top = arith.divsi %x, %fp : tensor<1024xi64>
%weighted = arith.muli %top, %f : tensor<1024xi64>
%offset = arith.addi %rev, %weighted : tensor<1024xi64>
%limit = tt.splat %length : i64 -> tensor<1024xi64>
%low = arith.constant dense<260> : tensor<1024xi64>
%upper_mask = arith.cmpi slt, %x, %limit : tensor<1024xi64>
%lower_mask = arith.cmpi sge, %x, %low : tensor<1024xi64>
%mask = arith.andi %upper_mask, %lower_mask : tensor<1024xi1>
%ps = tt.splat %p : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
%ptr = tt.addptr %ps, %offset : tensor<1024x!tt.ptr<f32>>, tensor<1024xi64>
%other = arith.constant dense<0x7FC00000> : tensor<1024xf32>
%v = tt.load %ptr, %mask, %other : tensor<1024x!tt.ptr<f32>>
%outs = tt.splat %out : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
%outp = tt.addptr %outs, %r32 : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
tt.store %outp, %v : tensor<1024x!tt.ptr<f32>>
tt.return
} }
