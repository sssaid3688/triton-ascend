module {
 tt.func @proof_guard_rem_narrow_cast_i64(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
  %range = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %r = arith.extsi %range : tensor<32xi32> to tensor<32xi64>
  %row1 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
  %col1 = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi64> -> tensor<1x32xi64>
  %row = tt.broadcast %row1 : tensor<32x1xi64> -> tensor<32x32xi64>
  %col = tt.broadcast %col1 : tensor<1x32xi64> -> tensor<32x32xi64>
  %D = arith.constant dense<128> : tensor<32x32xi64>
  %phase = arith.constant dense<1> : tensor<32x32xi64>
  %stride = arith.constant dense<256> : tensor<32x32xi64>
  %high = arith.muli %row, %D : tensor<32x32xi64>
  %low = arith.addi %col, %phase : tensor<32x32xi64>
  %x = arith.addi %high, %low : tensor<32x32xi64>
  %narrow = arith.trunci %x : tensor<32x32xi64> to tensor<32x32xi8>
  %wrapped = arith.extsi %narrow : tensor<32x32xi8> to tensor<32x32xi64>
  %q = arith.divsi %wrapped, %D : tensor<32x32xi64>
  %rmd = arith.remsi %wrapped, %D : tensor<32x32xi64>
  %qd = arith.muli %q, %D : tensor<32x32xi64>
  %full = arith.addi %qd, %rmd : tensor<32x32xi64>
  %yp = arith.muli %row, %stride : tensor<32x32xi64>
  %yi = arith.addi %yp, %col : tensor<32x32xi64>
  %xs = tt.splat %X : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
  %ys = tt.splat %Y : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>>
  %xp = tt.addptr %xs, %rmd : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi64>
  %out = tt.addptr %ys, %yi : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi64>
  %v = tt.load %xp : tensor<32x32x!tt.ptr<f32>>
  tt.store %out, %v : tensor<32x32x!tt.ptr<f32>>
  tt.return
 }
}
