// RUN: triton-opt %s --triton-to-structured="optimize-dynamic-offset=true enable-composite-index-linearization=false" --canonicalize | FileCheck %s
// RUN: triton-opt %s --triton-to-structured="optimize-dynamic-offset=true enable-composite-index-linearization=true" --canonicalize | FileCheck %s
// Empty logical intervals may begin exactly one past the tile. The generated
// zero-length slice must use a legal offset even before canonicalization can
// prove its dynamic length is zero. Both the scalar and nonuniform `other`
// paths must remain verifiable (and preserve `other` at execution).
// CHECK-LABEL: tt.func public @empty_i32(
// CHECK: tt.return
// CHECK-LABEL: tt.func public @empty_i64(
// CHECK: tt.return
module {
tt.func public @empty_i32(%p: !tt.ptr<f32>, %length: i32) -> tensor<32xf32> {
%shift = arith.constant 165 : i32
%r32 = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
%s = tt.splat %shift : i32 -> tensor<32xi32>
%x = arith.addi %s, %r32 : tensor<32xi32>
%f = arith.constant dense<31> : tensor<32xi32>
%period = arith.constant dense<2> : tensor<32xi32>
%fp = arith.constant dense<62> : tensor<32xi32>
%q = arith.constant dense<9> : tensor<32xi32>
%fpq = arith.constant dense<558> : tensor<32xi32>
%pitch = arith.constant dense<129> : tensor<32xi32>
%offset = arith.divsi %x, %f : tensor<32xi32>
%limit = tt.splat %length : i32 -> tensor<32xi32>
%low = arith.constant dense<197> : tensor<32xi32>
%upper_mask = arith.cmpi slt, %x, %limit : tensor<32xi32>
%lower_mask = arith.cmpi sge, %x, %low : tensor<32xi32>
%mask = arith.andi %upper_mask, %lower_mask : tensor<32xi1>
%ps = tt.splat %p : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
%ptr = tt.addptr %ps, %offset : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
%other = arith.constant dense<-17.0> : tensor<32xf32>
%v = tt.load %ptr, %mask, %other : tensor<32x!tt.ptr<f32>>
tt.return %v : tensor<32xf32>
}
tt.func public @empty_i64(%p: !tt.ptr<f32>, %length: i64) -> tensor<64xf32> {
%shift = arith.constant 17 : i64
%r32 = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
%r = arith.extsi %r32 : tensor<64xi32> to tensor<64xi64>
%s = tt.splat %shift : i64 -> tensor<64xi64>
%x = arith.addi %s, %r : tensor<64xi64>
%f = arith.constant dense<5> : tensor<64xi64>
%period = arith.constant dense<3> : tensor<64xi64>
%fp = arith.constant dense<15> : tensor<64xi64>
%q = arith.constant dense<9> : tensor<64xi64>
%fpq = arith.constant dense<135> : tensor<64xi64>
%pitch = arith.constant dense<31> : tensor<64xi64>
%offset = arith.divsi %x, %f : tensor<64xi64>
%limit = tt.splat %length : i64 -> tensor<64xi64>
%low = arith.constant dense<81> : tensor<64xi64>
%upper_mask = arith.cmpi slt, %x, %limit : tensor<64xi64>
%lower_mask = arith.cmpi sge, %x, %low : tensor<64xi64>
%mask = arith.andi %upper_mask, %lower_mask : tensor<64xi1>
%ps = tt.splat %p : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
%ptr = tt.addptr %ps, %offset : tensor<64x!tt.ptr<f32>>, tensor<64xi64>
%rf = arith.sitofp %r : tensor<64xi64> to tensor<64xf32>
%quarter = arith.constant dense<0.25> : tensor<64xf32>
%scaled = arith.mulf %rf, %quarter : tensor<64xf32>
%minus = arith.constant dense<-17.0> : tensor<64xf32>
%other = arith.addf %scaled, %minus : tensor<64xf32>
%v = tt.load %ptr, %mask, %other : tensor<64x!tt.ptr<f32>>
tt.return %v : tensor<64xf32>
}
}
