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

The current snapshot is `period-tile-repair-20261201-r9`. Its identical source
manifest has compiled successfully for ARM (A2/A3) and x86 (A5):
`4d0856417fa82c8397ec8487b22d7eb798069cec74ce51079c4ff9c5cfcfba21`.
The ARM build has also been installed in the isolated A2 candidate directory.

This snapshot additionally handles nested loop-origin splats and keeps
reconstructed pointer shapes canonical across repeated pass invocations.
For elementwise load fallback values, it retains the memory mask and restores
`other` through a post-load select. **The latter change is not yet correct on
A3; this checkpoint must not be treated as an accepted release.**

| Check | Observed result |
| --- | --- |
| Native pass checks on A5 | 134/134 completed and were idempotent; the set includes expected conservative fallbacks |
| A5 device boundary checks, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed |
| A3 device boundary checks, SIMD mode | 16/24 passed; 8 elementwise-`other` cases produced numerical errors |
| A2 device checks for this exact snapshot | Not yet run |

All 24 A3 cases compiled. Failing case indices are 2, 3, 6, 7, 10, 11, 14
and 15 in the internal boundary suite. Zero scalar-load counts on A5 do not
establish successful SIMD conversion, because its mixed mode can use SIMT.
No new performance claim is made for this snapshot.

Earlier in this repair, the 512x128x128 GEMM recovered two 32x32 input
transfers. Its measured adapter IR, lowered offline without modification,
shows direct GM-to-L1 `hivm.hir.nd2nz` operations instead of scalar input reads
and input workspace round trips. The initial four-operator pilot passed
numerical and guard checks on A2, A3 and A5. Those results belong to the
earlier snapshot and do not certify the current boundary extensions.

A successful pass invocation or a preserved expression must not be counted
as successful structured lowering. Broader correctness, lower-IR and
performance qualification remains in progress.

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
