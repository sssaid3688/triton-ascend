module {
  tt.func public @signed_i64_uniform(%arg: i64) -> (tensor<16xi64>, tensor<16xi64>) {
    %step = arith.constant 16 : i64
    %divisor = arith.constant dense<64> : tensor<16xi64>
    %pid32 = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid32 : i32 to i64
    %block = arith.muli %pid64, %step : i64
    %splat = tt.splat %block : i64 -> tensor<16xi64>
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %wide = arith.extsi %range : tensor<16xi32> to tensor<16xi64>
    %index = arith.addi %splat, %wide : tensor<16xi64>
    %q = arith.divsi %index, %divisor : tensor<16xi64>
    %r = arith.remsi %index, %divisor : tensor<16xi64>
    tt.return %q, %r : tensor<16xi64>, tensor<16xi64>
  }
}
