module {
  tt.func public @two_broadcast_axes(%arg: i32) -> (tensor<2x8xi32>, tensor<2x8xi32>) {
    %step = arith.constant 16 : i32
    %divisor = arith.constant dense<64> : tensor<2x8xi32>
    %pid32 = tt.get_program_id x : i32
    %block = arith.muli %pid32, %step : i32
    %splat = tt.splat %block : i32 -> tensor<2x8xi32>
    %row = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>
    %col = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %row2 = tt.expand_dims %row {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>
    %col2 = tt.expand_dims %col {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
    %rows = tt.broadcast %row2 : tensor<2x1xi32> -> tensor<2x8xi32>
    %cols = tt.broadcast %col2 : tensor<1x8xi32> -> tensor<2x8xi32>
    %eight = arith.constant dense<8> : tensor<2x8xi32>
    %row_offset = arith.muli %rows, %eight : tensor<2x8xi32>
    %lane = arith.addi %row_offset, %cols : tensor<2x8xi32>
    %index = arith.addi %splat, %lane : tensor<2x8xi32>
    %q = arith.divsi %index, %divisor : tensor<2x8xi32>
    %r = arith.remsi %index, %divisor : tensor<2x8xi32>
    tt.return %q, %r : tensor<2x8xi32>, tensor<2x8xi32>
  }
}
