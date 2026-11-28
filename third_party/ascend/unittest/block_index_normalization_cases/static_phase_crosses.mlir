module {
  tt.func public @static_phase_crosses(%arg: i32) -> (tensor<16xi32>, tensor<16xi32>) {
    %step = arith.constant 16 : i32
    %divisor = arith.constant dense<64> : tensor<16xi32>
    %base = arith.constant 63 : i32
    %splat = tt.splat %base : i32 -> tensor<16xi32>
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %index = arith.addi %splat, %range : tensor<16xi32>
    %q = arith.divsi %index, %divisor : tensor<16xi32>
    %r = arith.remsi %index, %divisor : tensor<16xi32>
    tt.return %q, %r : tensor<16xi32>, tensor<16xi32>
  }
}
