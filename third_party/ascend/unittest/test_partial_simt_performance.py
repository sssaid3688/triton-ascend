"""Paired A/B/A timing for generic dropped-digit loads without a full period.

These cases have a structured frontend decomposition but can still lower to
strided SIMT. They are measured separately from SIMD conversion successes.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
import traceback
import triton
import torch
import torch_npu
import triton._C.libtriton as native
from composite_test_resources import wait_exclusive
from test_hierarchical_npu import make_kernel, addresses, conversion
from test_composite_npu import prepare_timed_batches


def main(args):
    out = Path(args.out).resolve()
    if Path('/home/oyhj/triton_cann') not in out.parents:
        raise ValueError('Output must remain in the workspace')
    out.mkdir(parents=True, exist_ok=True)
    frozen = hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
    wait_exclusive('partial_simt_performance', out)
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    launch = triton.jit(make_kernel().fn, do_not_specialize=['PHASE','LOWER','UPPER'])
    records = []
    for dtype in ('float32', 'bfloat16'):
      for d, period, pitch, phase in ((63, 7, 31, 64), (129, 5, 7, 386), (4096, 2, 129, 1)):
       for mask_kind in ('full', 'global_interior'):
        n = 128 * 256
        case = dict(family='dropped_digit', divisor=d, period=period,
                    radix=5, pitch=pitch, block=128, blocks=256, phase=phase,
                    stride=1, bits=64, dynamic_phase=True, other='nonzero',
                    origin_form='distributed', lower=phase+(mask_kind=='global_interior'),
                    upper=phase+n-(mask_kind=='global_interior'), mask_kind=mask_kind)
        name = f'{dtype}-d{d}-{mask_kind}'
        row = dict(name=name, case=case, dtype=dtype, versions={},
                   mask_scope='Global interval; global_interior excludes only the first and last lane across all 256 tiles.',
                   do_not_specialize=['PHASE','LOWER','UPPER'])
        try:
            indexes = torch.tensor(addresses(case), dtype=torch.int64)
            size = int(indexes.max()) + 1
            source = (((torch.arange(size, dtype=torch.int64)*37)%10007).float()/16).to(getattr(torch, dtype))
            x = torch.arange(n)+phase
            mask = (x>=case['lower']) & (x<case['upper'])
            expected = torch.where(mask, source[indexes], torch.tensor(-17., dtype=source.dtype))
            inp = source.npu()
            launches = {}
            outputs = {}
            for enabled in (False, True):
                backing = torch.full((n+64,), -12345., dtype=source.dtype, device='npu')
                outputs[enabled] = backing
                output_view=backing[32:32+n]
                def run(output_view=output_view, enabled=enabled):
                    return launch[(case['blocks'],)](inp, output_view,
                        case['phase'], case['lower'], case['upper'],
                        FAMILY=case['family'], D=d, PERIOD=period, RADIX=5,
                        PITCH=pitch, B=128, STRIDE=1, BITS=64, DYNAMIC=True,
                        STATIC_PHASE=phase, OTHER='nonzero', ORIGIN_FORM='distributed',
                        optimize_dynamic_offset=True,
                        enable_composite_index_linearization=enabled,
                        enable_mask_fallback_conversion=False)
                launches[enabled] = run
                compiled = run()
                torch.npu.synchronize()
                actual = backing.cpu()
                torch.testing.assert_close(actual[32:32+n], expected, rtol=0, atol=0)
                guard = torch.tensor(-12345., dtype=source.dtype)
                assert bool((actual[:32]==guard).all() and (actual[32+n:]==guard).all())
                folder = out/name/str(enabled)
                folder.mkdir(parents=True, exist_ok=True)
                for stage in ('ttir', 'ttadapter', 'bcmlir'):
                    if isinstance(compiled.asm.get(stage), str):
                        (folder/(stage+'.mlir')).write_text(compiled.asm[stage])
                row['versions'][str(enabled)] = dict(
                    numerical_ok=True,
                    ttir_signature=next(line for line in compiled.asm['ttir'].splitlines() if 'tt.func ' in line),
                    conversion=conversion(compiled.asm['ttir'], compiled.asm['ttadapter'], int(mask.sum())))
            if not args.correctness_only:
                for enabled in (False, True):
                    for _ in range(10): launches[enabled]()
                torch.npu.synchronize()
                def reset(enabled):outputs[enabled].fill_(-12345.)
                def validate(enabled):
                    actual=outputs[enabled].cpu()
                    torch.testing.assert_close(actual[32:32+n],expected,rtol=0,atol=0)
                    sentinel=torch.tensor(-12345.,dtype=actual.dtype)
                    assert bool((actual[:32]==sentinel).all() and (actual[32+n:]==sentinel).all()),'store touched guard after timing/replay'
                batches,row['timing']=prepare_timed_batches(launches,True,reset,validate)
                rounds = []
                for r in range(5):
                    values = {}
                    order = [('baseline_a',False),('candidate',True),('baseline_b',False)]
                    if r%2: order.reverse()
                    for label, enabled in order:
                        start=torch.npu.Event(enable_timing=True)
                        end=torch.npu.Event(enable_timing=True)
                        start.record()
                        batches[enabled]()
                        end.record(); torch.npu.synchronize()
                        values[label]=start.elapsed_time(end)*1000/100
                    rounds.append(values)
                row['rounds_us']=rounds
                row['paired_speedups']=[statistics.mean([v['baseline_a'],v['baseline_b']])/v['candidate'] for v in rounds]
                row['aa_relative_noise']=[abs(v['baseline_a']/v['baseline_b']-1) for v in rounds]
                row['median_speedup']=statistics.median(row['paired_speedups'])
                row['aa_relative_noise_median']=statistics.median(row['aa_relative_noise'])
                row['aa_relative_noise_max']=max(row['aa_relative_noise'])
                row['performance_interpretation']='Compare paired raw rounds against A/A spread; no automatic significance claim.'
            for enabled, backing in outputs.items():
                actual=backing.cpu()
                torch.testing.assert_close(actual[32:32+n], expected, rtol=0, atol=0)
                guard=torch.tensor(-12345.,dtype=actual.dtype)
                assert bool((actual[:32]==guard).all() and (actual[32+n:]==guard).all()),'output guard changed after timing'
            torch.testing.assert_close(inp.cpu(), source, rtol=0, atol=0)
            row['ok']=True
        except Exception:
            row.update(ok=False, error=traceback.format_exc())
        records.append(row)
        current=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()
        report=dict(native_sha256_before=frozen, native_sha256_after=current,
                    scope='Generic noncontiguous dropped-digit access, B < D*period; static classification is separate from measured performance.', rows=records)
        (out/'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)
        if not row['ok'] or current!=frozen: return 1
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--correctness-only', action='store_true')
    raise SystemExit(main(parser.parse_args()))
