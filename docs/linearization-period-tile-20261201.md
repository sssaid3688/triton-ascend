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

The source snapshot is `period-tile-repair-20261201-r24`. A3 and A5 builds
used the identical source manifest `fff238594a5f4e70fab7e0f93f9606577938e3aba3f9ad5f60bb7a780bd84b03`; the matching ARM compiler
and source overlay were copied to A2 and verified. Baseline binaries were
not modified.

**This is an experimental source checkpoint, not a qualified release. A3
still has a device execution failure.** It is uploaded at the user's request
so the current code and its limitations are preserved together.

Since r20, segmented loads assemble complete, disjoint partitions with
`tensor.concat`. The original masked fallback is restored after assembly;
singleton masks are broadcast before intersection. Wholly inactive pieces
use their fallback slice without a memory load, avoiding an uninitialized
concat input. Rank-two strided carriers remain bounded and padded to a
32-byte block, with padding excluded by the real memory mask.

The current r24 experiment recovers logical lanes from certain strided
carriers with a local `tt.gather`. It was intended to separate the transfer
layout from later concat/transpose alignment. A3's failure below means this
experiment is **not accepted as the final repair**, and must not be assumed
to improve correctness or performance over r23 or r20.

Affected kernels still carry `tts.require_dense_segment_layout`; the A2/A3
backend disables automatic storage alignment for the marked kernel. This
setting is kernel-wide. Unmarked kernels and the A5 backend retain their
existing options. Disabling that option alone does not prevent mandatory
alignment introduced by later transpose operations.

| Check on this exact r24 snapshot | Observed result |
| --- | --- |
| Native pass checks | 193/193 passed and were idempotent; includes intentional conservative fallbacks |
| Independent transformed-load IR checks | 24/24 varying-tile cases passed values and active-read-address checks |
| A5 rectangle device suite, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed |
| A5 varying-tile device sweep, mixed SIMT/SIMD mode | 24/24 numerical and guard checks passed |
| A3 varying-tile device sweep, SIMD mode | Indices 0-3 passed; index 4 compiled but caused device error 507035; indices 5-23 subsequently failed in the same faulted process |
| A2 r24 device qualification | Not run; matching source and compiler were copied and hash-verified only |
| A3 r24 rectangle/generalized and A5 r24 generalized suites | Not run |
| Final r24 performance qualification | Pending; no r24 speedup claim |

The first failing A3 case is a 16 x 8 tile with period 127, phase 124,
stride 3, i32 coordinates and NaN fallback, in the quotient-address family
(`kind=1`). The runtime reports abnormal vector-core execution and an
invalid-GM-address diagnostic. This does not identify the faulty lowering
operation by itself. Later failures in that process cannot be counted as
19 independent kernel failures or passes; those cases need independent
reruns after repair. Exact inputs and outcome classifications are saved in
`linearization-period-tile-r24-validation.json`.

These are correctness results, not SIMD conversion rates. Frontend and
interpreter success do not establish device correctness; absence of scalar
loads on A5 alone does not establish SIMD conversion in mixed mode. Earlier
r19/r20 qualification and performance results do not apply to this snapshot.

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
