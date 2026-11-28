module {
  tt.func public @nonunit_stride_uniform(%arg: i32) -> (tensor<16xi32>, tensor<16xi32>) {
    %step = arith.constant 64 : i32
    %divisor = arith.constant dense<96> : tensor<16xi32>
    %pid32 = tt.get_program_id x : i32
    %block = arith.muli %pid32, %step : i32
    %splat = tt.splat %block : i32 -> tensor<16xi32>
    %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %stride = arith.constant dense<2> : tensor<16xi32>
    %strided = arith.muli %range, %stride : tensor<16xi32>
    %index = arith.addi %splat, %strided : tensor<16xi32>
    %q = arith.divsi %index, %divisor : tensor<16xi32>
    %r = arith.remsi %index, %divisor : tensor<16xi32>
    tt.return %q, %r : tensor<16xi32>, tensor<16xi32>
  }
}
