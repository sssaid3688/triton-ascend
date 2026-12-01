module {
 tt.func @loop_rem_i64_d30_t8_lo0_step8_hi120(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
  %lo = arith.constant 0 : i64
  %hi = arith.constant 120 : i64
  %step = arith.constant 8 : i64
  scf.for %iv = %lo to %hi step %step : i64 {
  %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %r = arith.extsi %range : tensor<8xi32> to tensor<8xi64>
  %row1 = tt.expand_dims %r {axis = 1 : i32} : tensor<8xi64> -> tensor<8x1xi64>
  %col1 = tt.expand_dims %r {axis = 0 : i32} : tensor<8xi64> -> tensor<1x8xi64>
  %row = tt.broadcast %row1 : tensor<8x1xi64> -> tensor<8x8xi64>
  %col = tt.broadcast %col1 : tensor<1x8xi64> -> tensor<8x8xi64>
  %D = arith.constant dense<30> : tensor<8x8xi64>
  %phase = tt.splat %iv : i64 -> tensor<8x8xi64>
  %stride = arith.constant dense<256> : tensor<8x8xi64>
  %high = arith.muli %row, %D : tensor<8x8xi64>
  %low = arith.addi %col, %phase : tensor<8x8xi64>
  %x = arith.addi %high, %low : tensor<8x8xi64>
  %q = arith.divsi %x, %D : tensor<8x8xi64>
  %rmd = arith.remsi %x, %D : tensor<8x8xi64>
  %qd = arith.muli %q, %D : tensor<8x8xi64>
  %full = arith.addi %qd, %rmd : tensor<8x8xi64>
  %yp = arith.muli %row, %stride : tensor<8x8xi64>
  %yi = arith.addi %yp, %col : tensor<8x8xi64>
  %xs = tt.splat %X : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %ys = tt.splat %Y : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %xp = tt.addptr %xs, %rmd : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi64>
  %out = tt.addptr %ys, %yi : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi64>
  %v = tt.load %xp : tensor<8x8x!tt.ptr<f32>>
  tt.store %out, %v : tensor<8x8x!tt.ptr<f32>>
   scf.yield
  }
  tt.return
 }
}
