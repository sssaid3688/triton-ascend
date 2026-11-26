"""Original-width affine-coordinate gates with a modular integer oracle.

Compile-only by default. --device launches the exact compiled specialization
with runtime origins; every potentially read pointer stays in the allocation.
These tests cover negative/wrapping inputs as required safe fallbacks, not as
claims that such domains receive a structured implementation.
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
def kernel(P, O, FIRST, SECOND, BITS: tl.constexpr, CROSS: tl.constexpr,
           NESTED: tl.constexpr, B: tl.constexpr):
    lane = tl.arange(0, B)
    if BITS == 64 and not CROSS:
        narrow = lane.to(tl.int64) + FIRST.to(tl.int64)
    else:
        narrow = lane + FIRST.to(tl.int32)
    if BITS == 64:
        x = narrow.to(tl.int64) + SECOND.to(tl.int64)
    else:
        x = narrow + SECOND.to(tl.int32)
    if NESTED:
        offset = (x // 3) % 2
    else:
        offset = x % 3
    other = tl.where(lane % 3 == 0, float('nan'), -17. + lane * .25)
    value = tl.load(P + offset, x >= 0, other)
    tl.store(O + lane, value)


def wrap(value, width):
    return (value + (1 << (width - 1))) % (1 << width) - (1 << (width - 1))


def manifest():
    rows = [dict(kind='cross_width_wrap', bits=64, cross=True,
                 first=(1 << 31) - 8, second=1 << 31)]
    for bits in (32, 64):
        maximum = (1 << (bits - 1)) - 1
        for kind, a, b in [('double_max', maximum, maximum),
                           ('tile_wrap', maximum - 7, 0),
                           ('near_max_safe', maximum - 15, 0),
                           ('ordinary_safe', 13, 5),
                           ('modular_origin_safe', -(1 << (bits - 1)),
                            -(1 << (bits - 1)) + 7)]:
            rows.append(dict(kind=kind, bits=bits, cross=False, first=a, second=b))
    return rows


def main(args):
    out = Path(args.out).resolve()
    if Path('/home/oyhj/triton_cann') not in out.parents:
        raise ValueError('Results must stay in triton_cann')
    out.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    if args.device:
        import torch
        import torch_npu  # noqa: F401
        from composite_test_resources import wait_exclusive
        wait_exclusive('coordinate_width', out)
        torch.set_num_threads(1)
        torch.npu.set_device(0)
    target = GPUTarget('npu', 'Ascend950PR_9579', 0)
    rows = []
    for case in manifest():
      for nested in (False, True):
       for enabled in (False, True):
        name = f'{case["kind"]}-i{case["bits"]}-nested{nested}-on{enabled}'
        row = dict(name=name, case=case, nested=nested, enabled=enabled,
                   compilation='not_run', numerical='not_run')
        try:
            constants = dict(BITS=case['bits'], CROSS=case['cross'], NESTED=nested, B=16)
            compiled = triton.compile(triton.compiler.ASTSource(kernel,
                signature=dict(P='*fp32', O='*fp32', FIRST='i64', SECOND='i64'),
                constexprs=constants), target=target,
                options=dict(optimize_dynamic_offset=True,
                    enable_composite_index_linearization=enabled,
                    enable_mask_fallback_conversion=False))
            for stage in ('ttir', 'ttadapter'):
                (out / f'{name}.{stage}').write_text(compiled.asm[stage])
            row['compilation'] = 'passed'
            if args.device:
                memory = torch.tensor([1.25, 7.5, 18.75], dtype=torch.float32)
                p = memory.npu()
                backing = torch.full((48,), -12345., device='npu')
                dest = backing[16:32]
                # Launch this exact compiled specialization, avoiding runtime
                # integer specialization that could erase the tested pattern.
                compiled[(1, 1, 1)](p, dest, case['first'], case['second'])
                torch.npu.synchronize()
                expected = []
                for lane in range(16):
                    narrow = 32 if case['cross'] else case['bits']
                    x = wrap(wrap(lane + case['first'], narrow) + case['second'], case['bits'])
                    value = float('nan') if lane % 3 == 0 else -17. + .25 * lane
                    if x >= 0:
                        address = (x // 3) % 2 if nested else x % 3
                        value = memory[address].item()
                    expected.append(value)
                actual = backing.cpu()
                torch.testing.assert_close(actual[16:32], torch.tensor(expected),
                                           rtol=0, atol=0, equal_nan=True)
                assert bool((actual[:16] == -12345.).all())
                assert bool((actual[32:] == -12345.).all())
                torch.testing.assert_close(p.cpu(), memory, rtol=0, atol=0)
                row['numerical'] = 'passed'
            row['ok'] = True
        except Exception:
            row.update(ok=False, error=traceback.format_exc())
        rows.append(row)
        report = dict(native_sha256=source_hash, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      scope='Runtime origin width/wrap correctness; static counterparts covered by CPU IR tests', rows=rows)
        (out / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)
        if not row['ok']:
            return 1
    assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest() == source_hash
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', action='store_true')
    raise SystemExit(main(parser.parse_args()))
