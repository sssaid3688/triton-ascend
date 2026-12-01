# Period and tile linearization repair — development snapshot

This branch contains the ongoing December 1 repair on top of
`unaligned-linearization-fix` (`6b91762`). It is a source checkpoint, not a
completed performance or correctness qualification.

## Changes

- Recompose signed `(x / D) * D + x % D` for the same SSA dividend, positive
  constant divisor and integer type.
- Prove finite loop induction ranges and congruences. A 32-lane tile can start
  at phases 0, 32, 64 or 96 within a 128-element period without crossing it.
- Recover coordinate terms through broadcast and expand-dims operations while
  checking nonnegative ranges and original-width overflow.
- Split static crossing axes into at most eight rectangular leaves, retaining
  independent axes, masks, fallback values and memory attributes. For example,
  phase 112 and length 32 within period 128 become two 16-lane pieces.
- Prove disjoint store addresses using static mixed-radix coordinate intervals;
  retain the original operation when this proof fails.
- Omit provably empty pieces and rebuild boundary masks on their own axes.

## Validation status at this commit

The current snapshot is `period-tile-repair-20261201-r7`. Its identical source
manifest has compiled successfully for ARM (A2/A3) and x86 (A5):
`13bc4a71fb2480b201eb8103e48fee64f95a544dcc20a24e387eb49226397eaa`.
Device acceptance for this exact snapshot is still pending.

Earlier in this repair, the 512×128×128 GEMM recovered two 32×32 input
transfers. Its measured adapter IR, lowered offline without modification,
shows direct GM-to-L1 `hivm.hir.nd2nz` operations instead of scalar input reads
and input workspace round trips. The initial four-operator pilot passed
numerical and guard checks on A2, A3 and A5. Those results belong to the
earlier snapshot and do not certify the current boundary extensions.

The preceding boundary candidate passed 133 native pass and idempotence
checks, including conservative fallbacks. Actual A3 compilation subsequently
exposed four all-invalid/single-lane failures (`undefined symbol: malloc`) and
remaining scalar accesses. This snapshot contains the attempted fixes; their
device verification is not yet complete. A successful pass invocation or
preserved expression must not be counted as successful structured lowering.

## Native regressions

After building this checkout, run:

```sh
python third_party/ascend/unittest/test_period_tile_repair.py \
  --python-root "$PWD/python" --out /path/to/new-test-output
```

The 124 synthetic cases cover typed quotient/remainder reconstruction,
nonzero phases, loop domains, crossing rectangles and conservative store
fallbacks. Native checks do not replace complete backend and device tests.
Arbitrary dynamic crossing phases, negative or potentially overflowing
coordinates, ambiguous stores and combinations exceeding the segment budget
remain outside the added static-rectangle path.
