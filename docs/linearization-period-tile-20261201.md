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

The current source snapshot is `period-tile-repair-20261201-r17`. Its identical
source manifest compiled successfully for ARM (A2/A3) and x86 (A5):
`f9b152806c2107fcaa3a0b6ce5ae8b2e4ab7ea230189e1d6b8b4b3a3f017d47e`. The ARM build was copied with hash verification into the
isolated A2 candidate directory. Frozen sources and baseline binaries were
not modified.

**This is a development checkpoint with a known A3 numerical error, not an
accepted release.** The source is published to preserve and reproduce the
current work; cross-platform qualification remains incomplete.

Since r9, segmented loads restore elementwise `other` values with a select
protected from downstream slice folding. Logical masks are reconstructed at
the original shape rather than assembled through partial boolean slices.
Range-proven fallback arithmetic may use i32; address widths are preserved.
The current trial also permutes non-unit-stride fragment transfers while
reconstructing pointer and mask axes explicitly. This trial has not eliminated
the remaining A3 error.

| Check on this exact snapshot | Observed result |
| --- | --- |
| Native pass checks | 169/169 passed and were idempotent; includes intentional conservative fallbacks |
| Independent interpretation of transformed load IR | 36/36 value and active-read-address checks passed; input TTIR was captured by the r15 device suite |
| A5 rectangle device suite, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed |
| A5 generalized device suite, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed, including two intentional over-budget fallbacks |
| A3 rectangle device suite, SIMD mode | All 24 compiled; 23 passed and case 15 produced a numerical error |
| A3 full generalized device suite on r17 | Not yet run; diagnostic subsets with changed backend options are not qualification results |
| A2 device suites on r17 | Not yet run |

The failing A3 case uses a 32x32 tile, remainder divisor 65, initial phase 49,
stride 2, i64 address arithmetic, and elementwise fallback values. Its address
is `256*r + (49 + 2*c) % 65`; the mask retains `r < 31`, `2 <= c < 30` and
`(49 + 2*c) % 65 < 60`. The exact test is case 15 in
`test_period_tile_rectangle_device.py`; 682 active lanes differed from the
independent reference. Preserve this regression until the backend transfer
issue is resolved.

These device counts measure correctness, not SIMD conversion rate. Absence of
scalar loads on A5 is insufficient evidence of SIMD conversion in mixed mode.
No performance claim is made for r17.

Earlier r15 checks preserved 1,768 historical interpreter/address tests with
1,186 structured conversions both before and after the change. Of 150 provably
aligned cases, 147 had identical normalized IR and three had fewer slices;
none gained branches, memory operations, slices or div/rem. These checks must
be repeated for the final accepted revision.

The initial repair's 512x128x128 GEMM recovered two 32x32 input transfers.
Its measured adapter IR, lowered offline without modification, shows direct
GM-to-L1 `hivm.hir.nd2nz` operations instead of scalar input reads and input
workspace round trips. Initial four-operator pilots passed numerical and
guard checks on A2, A3 and A5. Those results belong to the earlier revision
and do not certify the current boundary extensions.

## Reproducing the regression suites

After building this checkout with the required Ascend dependencies, run the
native pass tests without initializing a device:

```sh
python third_party/ascend/unittest/test_period_tile_repair.py \
  --python-root "$PWD/python" --out /path/to/new-native-output
```

The 169 fixtures cover typed quotient/remainder reconstruction, nonzero phases,
loop domains, crossing rectangles, actual kernel TTIR, conservative store
fallbacks, and negative/overflow/type-narrowing proof guards. Expected
fallbacks are checked separately from successful transformations.

For device checks, activate a compatible PyTorch/torch_npu/CANN environment,
choose a free card through `ASCEND_RT_VISIBLE_DEVICES`, and use separate new
output directories for each suite:

```sh
python third_party/ascend/unittest/test_period_tile_rectangle_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-rectangle-output
python third_party/ascend/unittest/test_period_tile_generalized_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-generalized-output
```

Set `--platform` to `a2`, `a3` or `a5`. A5 uses mixed SIMT/SIMD mode; A2/A3
use SIMD mode. `--arm off` disables `optimize_dynamic_offset` for the selected
checkout, rather than disabling every structured pass or selecting an older
compiler. The scripts check the loaded native-library hash, compare against
independent NumPy references, check output guards, save TTIR/adapter IR, and
exit nonzero if any case fails. The portable device entry points preserve the
tested kernels and reference checks; their packaging has been syntax-checked
but has not yet been rerun on the devices.

Arbitrary dynamic crossing phases, negative or potentially overflowing
coordinates, ambiguous stores and combinations exceeding the segment budget
remain outside the added static-rectangle path. A successful pass invocation
or a preserved expression is not a successful structured conversion.
