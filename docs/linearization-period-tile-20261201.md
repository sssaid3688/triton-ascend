# Period and tile linearization repair

This branch extends `unaligned-linearization-fix` (`6b91762`) with the bounded
period/tile repair. The final source snapshot is `period-tile-repair-20261201-r29`;
its complete source manifest is `6651bcda21d07057aa091204412af985efb19185125a6764f88d2aadead0757e`.
A2, A3 and A5 use this same compiler source; their frozen baselines are unchanged.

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

## Boundary representation and cost

Singleton inner axes do not need a physical inner-stride carrier. Other
rank-two strided carriers reserve the row alignment required by downstream
transpose/deinterleave: 32-byte blocks, or a double block for FP32 when the
row count does not supply that alignment. The true load mask excludes padding.
No explicit full-carrier copy or local-gather workaround is added.
Single-axis rank-two partitions use `tensor.concat`; multi-axis and higher-rank
partitions retain `tensor.insert_slice` assembly.

The original fallback is restored once after assembly. Wholly inactive pieces
use their fallback without a load. For static axis-local interval predicates,
r29 unions the cut-axis mask intervals in one dimension and broadcasts common
other-axis bounds once. Unsupported predicates or different other-axis bounds
retain the existing mask construction. Actual memory masks are unchanged.
For the `32 x 128`, period-30 example this changes four whole-tile boolean ORs
into four 128-element ORs. CSE retains two actual masked transfers: one shared
full-period transfer and one tail transfer. It does not load four identical
full periods separately.

Affected strided kernels carry `tts.require_dense_segment_layout`: automatic
storage alignment is disabled for that A2/A3 kernel so that a later repadding
does not break proportional deinterleave strides. This setting is kernel-wide.
Unmarked kernels and A5 retain their settings.

## Validation on r29

| Check | Result |
| --- | --- |
| Native pass regressions | 202/202 passed and idempotent; packaged runner also 202/202 |
| Independent transformed-load IR oracle | 60/60 values and active-read-address checks passed |
| A2 device correctness | 96/96, four suites of 24 |
| A3 device correctness | 96/96, four suites of 24 |
| A5 device correctness, mixed SIMT/SIMD | 96/96, four suites of 24 |
| Historical native checks against frozen nonaligned compiler | 1768/1768 pass in both, 1757 identical IR outputs, no lost conversions |
| Proven-aligned subset | 150 cases; 147 identical IR outputs; no added counted branches, loads, slices or div/rem |
| New boundary performance runs | 9/9 per platform: reference, guard and exact-Off checks pass |

Generalized indices 11 and 23 intentionally exceed the segment budget and
retain the original memory path. Correctness counts include these fallbacks;
they are not conversion success counts or SIMD rates. No numerical failure
was observed in these final device suites. This is bounded regression coverage,
not a proof over arbitrary inputs.

## Target GEMM and downstream memory transfers

The target is `512 x 128 x 128`, with 32-element reduction tiles. Its r29
recompile is byte-identical to the already measured r28 binary on every
platform, so the following timing applies to that same machine code. These
are retained measurements, not a new r29 sampling round.

Latency is in microseconds; speedup is **old Off / repaired On**.

| Platform | Old Off | Old On | Repaired On, identical binary | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A2 | 799.252 | 13.713 | 13.663 | 58.50x |
| A3 | 803.554 | 14.030 | 12.910 | 62.24x |
| A5 | 39.405 | 6.825 | 6.364 | 6.19x |

The lowered IR was captured from the actual measured backend input. Adding
only the diagnostic IR-printing option produced byte-identical binaries for
all nine target runs (three variants on three platforms). Repaired On and
old On each contain two direct input GM-to-L1 `hivm.hir.nd2nz` transfers,
without scalar input GM loops, indirect input loads or input GM-workspace
roundtrips. Old Off on A2/A3 contains scalar input loads inside 32-by-32 loops
and two input-workspace-to-L1 transfers. A5 old Off uses indirect input loads.

A2/A3 repaired On still has 16 KiB of **output** workspace for Cube-to-Vector
communication; eliminating input roundtrips does not mean eliminating all
workspace. A5's workspace argument is unused; its callback reports null,
not a measured numeric zero.

## Boundary timing

Each run uses three warmups, three samples and one round. Boundary probes use
20 kernel launches per graph replay and report the median per-kernel time.
All variants use the same inputs and masks. Old Off is the frozen old compiler
with `optimize_dynamic_offset=False`; Old On uses that compiler with `True`;
repaired On uses r29 with `True`. Off does not disable every structured pass.
A2/A3 use SIMD mode; A5 uses mixed SIMT/SIMD mode.

### D=128, phase=112, tile=32: 16 + 16

32 rows, FP32, nonzero scalar fallback; row and column tail masks.

| Platform | Old Off (us) | Old On (us) | r29 On (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A2 | 39.860 | 40.509 | 4.745 | 8.40x |
| A3 | 39.893 | 39.242 | 2.399 | 16.63x |
| A5 | 4.099 | 4.065 | 1.715 | 2.39x |

### D=30, phase=0, tile=128: 120 + 8

32 rows, FP32, i64 indices and per-lane fallback; remainder bound 29.

| Platform | Old Off (us) | Old On (us) | r29 On (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A2 | 564.199 | 564.621 | 4.904 | 115.05x |
| A3 | 565.128 | 563.384 | 7.215 | 78.33x |
| A5 | 7.602 | 7.091 | 3.325 | 2.29x |

### D=127, phase=126, stride=3, tile=8

16 rows, FP16 input and NaN fallback, including a singleton first segment.

| Platform | Old Off (us) | Old On (us) | r29 On (us) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| A2 | 12.568 | 12.202 | 5.080 | 2.47x |
| A3 | 12.381 | 12.837 | 4.976 | 2.49x |
| A5 | 2.716 | 2.692 | 1.700 | 1.60x |

The three-sample pilots do not establish stable small differences. The full
four-operator r28 pilots remain explicitly labeled r28 in the validation JSON;
some cases were slower than old On. In the r29 recompile check, the A3 attention
case has identical adapter/backend input but a nonidentical binary, so its
r28 time is not presented as a r29 measurement. A5 recompilation omits the
cached `ssbuffer.insertionOptimization` attribute but produces identical binary
bytes. Exact input, source, IR and binary hashes, samples and memory traces are
recorded in `linearization-period-tile-r29-validation.json`.

## Reproducing the regression suites

Build this checkout with its required Ascend dependencies, then run the native
pass checks without initializing a device:

```sh
python third_party/ascend/unittest/test_period_tile_repair.py \
  --python-root "$PWD/python" --out /path/to/new-native-output
```

The 202 fixtures cover typed quotient/remainder reconstruction, bounded loop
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
TTIR/adapter IR and exit nonzero on a failed case. The packaged native entry point was also run successfully (202/202). Device
results use the internal runners with the same kernels and references; the
packaged device and timing entry points have syntax/CLI checks, not a separate
device rerun of the packaging.

Arbitrary dynamic crossing phases, negative or potentially overflowing
coordinates, ambiguous stores and combinations exceeding the segment budget
remain outside the added static-rectangle path.

## Reproducing the boundary timing

Activate the compatible device environment and select a free card with
`ASCEND_RT_VISIBLE_DEVICES`. Pass separately built old and repaired checkouts;
the script isolates caches and launches each compiler in a separate process.

```sh
python third_party/ascend/unittest/benchmark_period_tile_boundary.py \
  --old-source /path/to/frozen-old-checkout --source "$PWD" \
  --platform a3 --out /path/to/new-boundary-timing-output
```

The script saves TTIR, adapter IR, outputs, source hashes, compilation wall time,
timing samples and numerical checks. It stops on an error and does not select
cards, change clocks or reset devices.
