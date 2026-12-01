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

The source snapshot is `period-tile-repair-20261201-r20`. ARM (A2/A3) and x86
(A5) builds used the identical source manifest:
`6db5e22d16e76bf8aad80847ee3ca51d569dea2603fe63d96e6b707a67abf64b`. Baseline binaries were not modified.

**This is a development checkpoint with known A3 failures, not an accepted
release.** It is published at the user's request while the repair continues.

Since r17, the transpose trial has been replaced by a bounded-capacity scheme
for rank-two segmented loads with non-unit inner strides. The inner carrier
is rounded to a 32-byte block; the original extent remains in the actual load
mask. Singleton mask axes are explicitly broadcast before intersecting this
extent mask. An independent IR interpreter checks both values and active
read addresses.

These loads mark the module with `tts.require_dense_segment_layout`. On A2/A3,
the backend disables automatic storage alignment for that marked kernel to
avoid repadding a dense deinterleave destination independently of its source.
This setting applies to the affected kernel, not only an individual buffer.
Unmarked kernels and the A5 backend keep their existing settings. This change
fixed the earlier regression set in r19; the wider r20 sweep below still
exposes unsupported or incorrect backend cases.

| Check on this exact r20 snapshot | Observed result |
| --- | --- |
| Native pass checks | 193/193 passed and were idempotent; includes intentional conservative fallbacks |
| Independent transformed-load IR checks | 60/60 values and active-read-address checks passed (36 existing cases plus 24 new sweep cases) |
| A5 generalized device suite, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed, including two intentional over-budget fallbacks |
| A5 varying-tile sweep, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed |
| A3 varying-tile sweep, SIMD mode | 6 passed; 6 numerical errors; 12 failures while compiling/running the backend |
| A2 r20 device qualification | Pending |
| A3 r20 rectangle and full generalized suites | Pending |
| A5 r20 rectangle suite | Pending |
| Final r20 performance qualification | Pending |

The wider sweep uses tile lengths 8, 16, 32 and 64, periods 30, 31, 63, 65,
127 and 129, and strides 2, 3 and 5. It includes NaN, nonzero and elementwise
fallback values, i32/i64 coordinates and unequal row/column extents.
A3 numerical-error indices are 3, 4, 9, 10, 15 and 16; backend-failure indices
are 7, 8, 12, 13, 14, 17, 18, 19, 20, 21, 22 and 23. The exact cases are in
`test_period_tile_sweep_device.py`, with per-case outcomes in
`linearization-period-tile-r20-validation.json`. Frontend or interpreter
success does not override these device failures.

These counts measure correctness, not SIMD conversion rate. Retaining an
expression is not a successful structured conversion; absence of scalar loads
on A5 alone does not establish SIMD conversion in mixed mode.

For context only, the preceding r19 snapshot passed all 48 existing device
checks on each of A2, A3 and A5. It also preserved 1,768 historical
interpreter/address checks, with 1,186 structured conversions in both the
frozen and candidate compilers. Among 150 provably aligned cases, 147 had
identical normalized IR and three had fewer slices; none gained branches,
memory operations, slices or div/rem. These results belong to r19 and must
not be represented as completed r20 qualification. No final r20 speedup is
claimed.

## Reproducing the regression suites

Build this checkout with its required Ascend dependencies, then run the native
pass checks without initializing a device:

```sh
python third_party/ascend/unittest/test_period_tile_repair.py \
  --python-root "$PWD/python" --out /path/to/new-native-output
```

The 193 fixtures cover typed quotient/remainder reconstruction, bounded loop
phases, crossing rectangles, singleton masks, actual kernel TTIR, store
fallbacks and negative/overflow/type-narrowing proof guards.

For device checks, activate a compatible PyTorch/torch_npu/CANN environment,
select a free card through `ASCEND_RT_VISIBLE_DEVICES`, and use a new output
directory for each suite:

```sh
python third_party/ascend/unittest/test_period_tile_rectangle_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-rectangle-output
python third_party/ascend/unittest/test_period_tile_generalized_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-generalized-output
python third_party/ascend/unittest/test_period_tile_sweep_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-sweep-output
```

Use `a2`, `a3` or `a5` for `--platform`. A5 uses mixed SIMT/SIMD mode; A2/A3
use SIMD mode. `--arm off` disables `optimize_dynamic_offset` for this checkout;
it neither selects an older compiler nor disables every structured pass.
The scripts compare against independent NumPy references, check guards, save
TTIR/adapter IR and exit nonzero on a failed case. The portable entry points
have been syntax/CLI checked; the results above are from the internal runners
using the same kernels and references, not a device rerun of the packaging.

Arbitrary dynamic crossing phases, negative or potentially overflowing
coordinates, ambiguous stores and combinations exceeding the segment budget
remain outside the added static-rectangle path.
