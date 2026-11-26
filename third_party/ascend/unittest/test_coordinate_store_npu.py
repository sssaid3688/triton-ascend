"""Masked periodic scatter stores with runtime origin and independent guards.

Compile-only by default. Device checks compare the entire allocation, including
holes between rows and both external sentinels. Negative origins are legitimate
fallback tests; only nonnegative coordinates are ever enabled by the mask.
"""
import argparse
import hashlib
import json
from pathlib import Path
import traceback
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
import triton._C.libtriton as native


@triton.jit
def scatter(P, ORIGIN, LOW, HIGH, B: tl.constexpr, D: tl.constexpr,
            GAP: tl.constexpr, BITS: tl.constexpr):
    lane = tl.arange(0, B)
    if BITS == 64:
        x = ORIGIN.to(tl.int64) + lane.to(tl.int64)
        lo = LOW.to(tl.int64)
        hi = HIGH.to(tl.int64)
    else:
        x = ORIGIN.to(tl.int32) + lane
        lo = LOW.to(tl.int32)
        hi = HIGH.to(tl.int32)
    offset = (x // D) * (D + GAP) + x % D
    tl.store(P + offset, lane.to(tl.float32) + .25, (x >= lo) & (x < hi))


def main(args):
    out = Path(args.out).resolve()
    if Path('/home/oyhj/triton_cann') not in out.parents:
        raise ValueError('Results must stay in triton_cann')
    out.mkdir(parents=True, exist_ok=True)
    frozen = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    if args.device:
        import torch
        import torch_npu  # noqa: F401
        from composite_test_resources import wait_exclusive
        wait_exclusive('coordinate_scatter_store', out)
        torch.set_num_threads(1)
        torch.npu.set_device(0)
    rows = []
    for block, divisor, gap in [(128, 7, 3), (1024, 65, 7)]:
      for bits in (32, 64):
       for enabled in (False, True):
        row = dict(block=block, divisor=divisor, gap=gap, bits=bits,
                   enabled=enabled, compilation='not_run', numerical='not_run')
        name = f'b{block}-d{divisor}-i{bits}-on{enabled}'
        try:
            compiled = triton.compile(triton.compiler.ASTSource(scatter,
                signature=dict(P='*fp32', ORIGIN='i64', LOW='i64', HIGH='i64'),
                constexprs=dict(B=block, D=divisor, GAP=gap, BITS=bits)),
                target=GPUTarget('npu', 'Ascend950PR_9579', 0),
                options=dict(optimize_dynamic_offset=True,
                    enable_composite_index_linearization=enabled,
                    enable_mask_fallback_conversion=False))
            for stage in ('ttir', 'ttadapter'):
                (out / f'{name}.{stage}').write_text(compiled.asm[stage])
            row['compilation'] = 'passed'
            if args.device:
                size = ((block + 4 * divisor) // divisor + 1) * (divisor + gap)
                checks = []
                for origin, low, high in [(0, 0, block), (1, 2, block),
                    (-3, 0, block // 2), (17, 17, 17),
                    (divisor * 3 - 1, divisor * 3, block),
                    (100, 129, 130)]:
                    actual = torch.full((size + 64,), -12345., device='npu')
                    expected = torch.full((size + 64,), -12345.)
                    writes = 0
                    for lane in range(block):
                        x = origin + lane
                        if low <= x < high:
                            assert x >= 0
                            offset = (x // divisor) * (divisor + gap) + x % divisor
                            assert 0 <= offset < size
                            expected[32 + offset] = lane + .25
                            writes += 1
                    compiled[(1, 1, 1)](actual[32:32+size], origin, low, high)
                    torch.npu.synchronize()
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                    checks.append(dict(origin=origin, low=low, high=high,
                                       active_writes=writes, all_guards_and_holes_unchanged=True))
                row.update(numerical='passed', checks=checks)
            row['ok'] = True
        except Exception:
            row.update(ok=False, error=traceback.format_exc())
        rows.append(row)
        (out / 'report.json').write_text(json.dumps(dict(native_sha256=frozen,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), rows=rows), indent=2))
        print(json.dumps(row), flush=True)
        if not row['ok']:
            return 1
    assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() == frozen
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', action='store_true')
    raise SystemExit(main(parser.parse_args()))
