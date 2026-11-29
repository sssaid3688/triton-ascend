module {
  tt.func public @uniform_large_period(%arg: i32) -> (tensor<256xi32>, tensor<256xi32>) {
    %step = arith.constant 256 : i32
    %divisor = arith.constant dense<4096> : tensor<256xi32>
    %pid32 = tt.get_program_id x : i32
    %block = arith.muli %pid32, %step : i32
    %splat = tt.splat %block : i32 -> tensor<256xi32>
    %range = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %index = arith.addi %splat, %range : tensor<256xi32>
    %q = arith.divsi %index, %divisor : tensor<256xi32>
    %r = arith.remsi %index, %divisor : tensor<256xi32>
    tt.return %q, %r : tensor<256xi32>, tensor<256xi32>
  }
}
