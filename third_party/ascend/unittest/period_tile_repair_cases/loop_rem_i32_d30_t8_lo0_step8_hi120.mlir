module {
 tt.func @loop_rem_i32_d30_t8_lo0_step8_hi120(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
  %lo = arith.constant 0 : i32
  %hi = arith.constant 120 : i32
  %step = arith.constant 8 : i32
  scf.for %iv = %lo to %hi step %step : i32 {
  %range = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %row1 = tt.expand_dims %range {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %col1 = tt.expand_dims %range {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %row = tt.broadcast %row1 : tensor<8x1xi32> -> tensor<8x8xi32>
  %col = tt.broadcast %col1 : tensor<1x8xi32> -> tensor<8x8xi32>
  %D = arith.constant dense<30> : tensor<8x8xi32>
  %phase = tt.splat %iv : i32 -> tensor<8x8xi32>
  %stride = arith.constant dense<256> : tensor<8x8xi32>
  %high = arith.muli %row, %D : tensor<8x8xi32>
  %low = arith.addi %col, %phase : tensor<8x8xi32>
  %x = arith.addi %high, %low : tensor<8x8xi32>
  %q = arith.divsi %x, %D : tensor<8x8xi32>
  %rmd = arith.remsi %x, %D : tensor<8x8xi32>
  %qd = arith.muli %q, %D : tensor<8x8xi32>
  %full = arith.addi %qd, %rmd : tensor<8x8xi32>
  %yp = arith.muli %row, %stride : tensor<8x8xi32>
  %yi = arith.addi %yp, %col : tensor<8x8xi32>
  %xs = tt.splat %X : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %ys = tt.splat %Y : !tt.ptr<f32> -> tensor<8x8x!tt.ptr<f32>>
  %xp = tt.addptr %xs, %rmd : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
  %out = tt.addptr %ys, %yi : tensor<8x8x!tt.ptr<f32>>, tensor<8x8xi32>
  %v = tt.load %xp : tensor<8x8x!tt.ptr<f32>>
  tt.store %out, %v : tensor<8x8x!tt.ptr<f32>>
   scf.yield
  }
  tt.return
 }
}
