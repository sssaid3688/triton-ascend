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

The current source snapshot is `period-tile-repair-20261201-r28`, with source
manifest `f1bffeea24195f39145f76f6575423947d98e7e4f0c9b83c68e115a2660fd9d7`. A3 and A5 builds and the A2 port use the same compiler
source. Frozen baseline binaries remain unchanged. This is a development
checkpoint; the remaining device suites, cross-platform performance and final
lowered-memory-transfer audit are still pending.

This update removes r24's local-gather experiment. Singleton inner axes do not
need a physical inner-stride carrier. Other rank-two strided carriers reserve
the row alignment required by downstream transpose/deinterleave: 32-byte
blocks, or a double block for FP32 when the row count does not supply that
alignment. Padding remains excluded by the true load mask. No explicit
full-carrier copy is added. Single-axis rank-two partitions use `tensor.concat`;
multi-axis and higher-rank partitions retain `tensor.insert_slice` assembly,
avoiding the nested transpose chains observed with concatenation on every axis.

The original masked fallback is restored after assembly. Singleton masks are
broadcast before intersection, and wholly inactive pieces use their original
fallback slice without a memory load. Affected kernels still carry
`tts.require_dense_segment_layout`; automatic storage alignment is disabled
for that A2/A3 kernel. This option is kernel-wide. Unmarked kernels and A5
retain their existing settings.

| Check on this exact r28 snapshot | Observed result |
| --- | --- |
| Native pass checks | 199/199 passed and were idempotent, including intentional fallbacks |
| Independent transformed-load IR checks | 60/60 passed values and active-read-address checks |
| A5 device suites, mixed SIMT/SIMD mode | Rectangle, generalized, varying-tile and singleton: 24/24 each |
| A3 device suites, SIMD mode | Generalized, varying-tile and singleton: 24/24 each; rectangle pending |
| A2 device suites, SIMD mode | Generalized and varying-tile: 24/24 each; rectangle and singleton pending |
| Historical native comparison against the frozen nonaligned compiler | 1768/1768 checks passed in both; no lost conversion or new semantic failures; 1757 identical IR outputs |
| Proven-aligned subset | 150 cases; 147 identical IR outputs; no additional counted branches, loads, slices or div/rem |
| A5 four-operator timing pilot | All 12 old-Off/old-On/candidate runs passed numerical and guard checks; both On outputs exactly match Off |
| Final cross-platform performance and lowered transfer audit | Pending |

Generalized indices 11 and 23 deliberately exceed the segment budget and
retain the original memory path. They are successful correctness checks,
not successful structured conversions. These counts are not SIMD rates;
absence of scalar adapter loads on A5 is insufficient evidence of SIMD
conversion in mixed mode. Earlier revision results are not r28 qualification.

The A5 pilot uses three warmups, three samples and one round. Its target GEMM
`512 x 128 x 128` measured 39.405 us for old Off, 6.825 us for old On and
6.364 us for the candidate (6.19x relative to old Off). Other pilot operators
were slower than old On in this short run, so this is not evidence of a stable
performance improvement over old On or a completed performance qualification.
Exact per-case results, hashes and timing samples are recorded in
`linearization-period-tile-r28-validation.json`. Old Off means
`optimize_dynamic_offset=False`, not that every structured pass is disabled.

## Reproducing the regression suites

Build this checkout with its required Ascend dependencies, then run the native
pass checks without initializing a device:

```sh
python third_party/ascend/unittest/test_period_tile_repair.py \
  --python-root "$PWD/python" --out /path/to/new-native-output
```

The 199 fixtures cover typed quotient/remainder reconstruction, bounded loop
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
python third_party/ascend/unittest/test_period_tile_singleton_device.py \
  --source "$PWD" --platform a3 --arm on --out /path/to/new-singleton-output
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
