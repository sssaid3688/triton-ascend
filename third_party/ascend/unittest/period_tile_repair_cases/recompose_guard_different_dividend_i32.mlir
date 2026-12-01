module { tt.func @recompose_guard_different_dividend_i32(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>, %input: i32, %other: i32) {
 %d = arith.constant dense<128> : tensor<32xi32>
 %e = arith.constant dense<127> : tensor<32xi32>
 %a = tt.splat %input : i32 -> tensor<32xi32>
 %b = tt.splat %other : i32 -> tensor<32xi32>
 %q = arith.divsi %a, %d : tensor<32xi32>
 %r = arith.remsi %b, %d : tensor<32xi32>
 %p = arith.muli %q, %d : tensor<32xi32>
 %i = arith.addi %p, %r : tensor<32xi32>
 %xp = tt.splat %X : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
 %ptr = tt.addptr %xp, %i : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
 %v = tt.load %ptr : tensor<32x!tt.ptr<f32>>
 %range = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
 %yp = tt.splat %Y : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
 %out = tt.addptr %yp, %range : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
 tt.store %out, %v : tensor<32x!tt.ptr<f32>>
 tt.return
} }