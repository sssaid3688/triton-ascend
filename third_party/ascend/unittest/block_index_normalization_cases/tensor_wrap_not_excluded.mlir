module {
  tt.func public @tensor_wrap_not_excluded(%arg: i32) -> (tensor<512xi32>, tensor<512xi32>) {
    %step = arith.constant 256 : i32
    %divisor = arith.constant dense<64> : tensor<512xi32>
    %pid32 = tt.get_program_id x : i32
    %block = arith.muli %pid32, %step : i32
    %splat = tt.splat %block : i32 -> tensor<512xi32>
    %range = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %index = arith.addi %splat, %range : tensor<512xi32>
    %q = arith.divsi %index, %divisor : tensor<512xi32>
    %r = arith.remsi %index, %divisor : tensor<512xi32>
    tt.return %q, %r : tensor<512xi32>, tensor<512xi32>
  }
}
