module {
  tt.func public @nonzero_dynamic_phase(%arg: i32) -> (tensor<128xi32>, tensor<128xi32>) {
    %step = arith.constant 128 : i32
    %divisor = arith.constant dense<16> : tensor<128xi32>
    %pid32 = tt.get_program_id x : i32
    %block = arith.muli %pid32, %step : i32
    %phase = arith.constant 1 : i32
    %base = arith.addi %block, %phase : i32
    %splat = tt.splat %base : i32 -> tensor<128xi32>
    %range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %index = arith.addi %splat, %range : tensor<128xi32>
    %q = arith.divsi %index, %divisor : tensor<128xi32>
    %r = arith.remsi %index, %divisor : tensor<128xi32>
    tt.return %q, %r : tensor<128xi32>, tensor<128xi32>
  }
}
