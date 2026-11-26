"""Preregistered 24-case clamp generalization benchmark; no adaptive sampling.

Use --write-preregistration PATH before measurements (stdlib only). Device runs
reuse the original microbenchmark kernel and graph batching helper unchanged.
"""
import argparse
import datetime
import hashlib
import json
import math
import random
import statistics
import traceback
from pathlib import Path

WORKSPACE=Path('/home/oyhj/triton_cann')
EXPECTED_NATIVE='a057264b5c3a545502ad3df3375c30330ad983b2bd2d6e8129fd93309f91258e'
ORDER_SEED=59420261126


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases():
    # Fixed before new measurements. Each dtype has three cases per block size.
    # Span is measured in unique final addresses, independent of divisor.
    templates=[
        (128,3,0,15,'one',-5),
        (128,5,2,'below','zero',1),
        (128,7,3,'at','lower_boundary',-1),
        (256,30,2,'above','middle',-17),
        (256,31,1,65,'upper_boundary_minus_one',7),
        (256,65,0,129,'one',-13),
        (512,130,4,129,'middle',-9),
        (512,3,0,257,'zero',3),
        (512,5,5,'at','upper_boundary',-7),
        (1024,7,1,129,'lower_boundary',-31),
        (1024,31,3,65,'lower_middle',15),
        (1024,65,0,257,'divisor_minus_one',-7),
    ]
    result=[]
    for dtype,width in [('float32',4),('bfloat16',2)]:
      for index,(b,d,lower,span,phase_kind,tail) in enumerate(templates):
        threshold=32//width
        span={'below':threshold-1,'at':threshold,'above':threshold+1}.get(span,span)
        upper=lower+span-1
        shift={'zero':0,'one':1,'lower_boundary':lower*d,
               'middle':(lower+1)*d+d//2,'lower_middle':lower*d+d//2,
               'upper_boundary_minus_one':(upper+1)*d-1,
               'upper_boundary':(upper+1)*d,'divisor_minus_one':d-1}[phase_kind]
        result.append(dict(id=f'{dtype}-{index+1:02d}',dtype=dtype,b=b,d=d,
            l=lower,u=upper,shift=shift,phase_kind=phase_kind,n=3*b+tail,
            span=span,address_span_bytes=span*width,i64=bool(index%2),
            expected_category='held_out_no_direction_preregistered'))
    random.Random(ORDER_SEED).shuffle(result)
    assert len(result)==24 and len({x['id'] for x in result})==24
    return result


def manifest_sha(manifest):
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def domain_evidence(case):
    """Exact input-domain arithmetic, not device branch instrumentation."""
    low=case['l']*case['d'];high=(case['u']+1)*case['d'];tiles=[]
    for pid in range(math.ceil(case['n']/case['b'])):
        size=min(case['b'],case['n']-pid*case['b'])
        first=case['shift']+pid*case['b'];end=first+size
        low_count=max(0,min(end,low)-first)
        high_count=max(0,end-max(first,high))
        middle=size-low_count-high_count
        tiles.append(dict(pid=pid,valid_lanes=size,first_coordinate=first,
            last_active_coordinate=end-1,last_carrier_coordinate=first+case['b']-1,
            lower_saturated_lanes=low_count,unclamped_lanes=middle,
            upper_saturated_lanes=high_count,
            all_active_lanes_inside_unclamped_domain=low_count==0 and high_count==0,
            whole_carrier_inside_unclamped_domain=first>=low and first+case['b']<=high))
    return dict(unclamped_coordinate_interval=[low,high],interval_convention='[low,high)',
        domain_length=high-low,any_complete_tile_can_fit=case['b']<=high-low,
        actual_active_tiles_wholly_inside=sum(x['all_active_lanes_inside_unclamped_domain'] for x in tiles),
        complete_carriers_wholly_inside=sum(x['whole_carrier_inside_unclamped_domain'] for x in tiles),
        tiles=tiles,
        interpretation='Exact for the recorded runtime integers. Predicts the mathematical interval-guard predicate only; does not prove which generated device branch executed.')


def dependencies():
    root=Path(__file__).resolve().parent
    return {name:dict(path=str(root/name),sha256=sha(root/name)) for name in
            ('test_composite_npu.py','test_hierarchical_npu.py','composite_test_resources.py')}


def preregister(path):
    destination=Path(path).resolve()
    if WORKSPACE not in destination.parents:raise ValueError('Output must remain in workspace')
    if destination.exists():raise ValueError('Preregistration already exists; preserve the original')
    destination.parent.mkdir(parents=True,exist_ok=True)
    manifest=cases()
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        manifest_sha256=manifest_sha(manifest),script_sha256=sha(__file__),
        expected_native_sha256=EXPECTED_NATIVE,dependencies=dependencies(),order_seed=ORDER_SEED,
        scope='Exactly 24 held-out parameter/dtype combinations; no data-dependent additions.',
        method='Same inputs and final native binary, composite flag Off/On, optimize_dynamic_offset=true. Five Off-A/On/Off-B bracket rounds, alternating bracket labels; 100 cached launches per event batch; graph replay with transparent common fallback.',
        decision_rule='Report every raw sample and paired ratio, median/max A/A discrepancy, and all-round directions. Stable regression signal requires each On slower than both Off brackets and smallest relative slowdown greater than maximum observed A/A discrepancy. Descriptive only, no significance claim.',
        kernel_specialization='Reuse original clamp_kernel JIT wrapper unchanged. N/SHIFT may receive normal Triton specialization; retain each actual TTIR signature and constants. Off/On arguments identical.',
        runtime_guard_evidence='Exact logical interval membership per active tile, plus saved actual IR. No claim of device branch instrumentation.',
        cases=[dict(**case,domain_evidence=domain_evidence(case)) for case in manifest])
    destination.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(preregistration=str(destination),sha256=sha(destination),
        manifest_sha256=plan['manifest_sha256'],script_sha256=plan['script_sha256'],cases=len(manifest))))


def main(args):
    if args.write_preregistration:
        preregister(args.write_preregistration);return 0
    if not args.out or not args.preregistration:
        raise ValueError('Device execution requires --out and --preregistration')
    out=Path(args.out).resolve()
    if WORKSPACE not in out.parents:raise ValueError('Output must remain in workspace')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise ValueError('Use a fresh output directory')
    plan_path=Path(args.preregistration).resolve();plan=json.loads(plan_path.read_text())
    manifest=cases()
    assert plan['manifest_sha256']==manifest_sha(manifest),'Preregistered cases changed'
    assert plan['script_sha256']==sha(__file__),'Script changed after preregistration'
    current_deps=dependencies()
    assert all(current_deps[name]['sha256']==item['sha256'] for name,item in plan['dependencies'].items()),'Dependencies changed after preregistration'
    # Imports and all device APIs occur only after the immutable plan check.
    import torch
    import torch_npu  # noqa: F401
    import triton
    import triton._C.libtriton as native
    from test_composite_npu import clamp_kernel,prepare_timed_batches
    from test_hierarchical_npu import conversion
    from composite_test_resources import wait_exclusive
    frozen=sha(native.__file__)
    assert frozen==args.expected_native_sha256,'Unexpected native binary'
    wait_exclusive('clamp_heldout_24',out)
    torch.npu.set_device(0);torch.set_num_threads(1)
    records=[]
    for case in manifest:
        row=dict(case=case,domain_evidence=domain_evidence(case),versions={})
        try:
            assert sha(native.__file__)==frozen,'Compiler changed'
            dtype=getattr(torch,case['dtype']);n=case['n'];b=case['b']
            index=torch.arange(n,dtype=torch.int64)
            address=((index+case['shift'])//case['d']).clamp(case['l'],case['u'])
            source=(((torch.arange(case['u']+1,dtype=torch.int64)*37)%10007).float()/16).to(dtype)
            expected=source[address];inp=source.npu();outputs={};launchers={};adapters={}
            sentinel=torch.tensor(-12345.,dtype=dtype)
            for enable in (False,True):
                backing=torch.full((n+64,),-12345.,dtype=dtype,device='npu');outputs[enable]=backing
                output=backing[32:32+n]
                def launch(output=output,enable=enable):
                    return clamp_kernel[(triton.cdiv(n,b),)](inp,output,n,case['shift'],
                        D=case['d'],L=case['l'],U=case['u'],B=b,I64=case['i64'],
                        optimize_dynamic_offset=True,enable_composite_index_linearization=enable,
                        enable_mask_fallback_conversion=False)
                launchers[enable]=launch;compiled=launch();torch.npu.synchronize()
                actual=backing.cpu()
                torch.testing.assert_close(actual[32:32+n],expected,rtol=0,atol=0)
                assert bool((actual[:32]==sentinel).all() and (actual[32+n:]==sentinel).all()),'store guard modified'
                folder=out/case['id']/str(enable);folder.mkdir(parents=True,exist_ok=True)
                artifacts={}
                for stage in ('ttir','ttadapter','bcmlir'):
                    text=compiled.asm.get(stage)
                    if isinstance(text,str):
                        artifact=folder/(stage+'.mlir');artifact.write_text(text)
                        artifacts[stage]=dict(path=str(artifact),sha256=sha(artifact))
                adapters[enable]=compiled.asm['ttadapter']
                row['versions'][str(enable)]=dict(numerical_ok=True,ir_artifacts=artifacts,
                    ttir_signature=next(line for line in compiled.asm['ttir'].splitlines() if 'tt.func ' in line),
                    conversion=conversion(compiled.asm['ttir'],compiled.asm['ttadapter'],n),
                    static_guard_sites=compiled.asm['ttadapter'].count('scf.if'),
                    indirect_load_calls=sum('call @triton_indirect_load' in line for line in compiled.asm['ttadapter'].splitlines()),
                    stride_load_calls=sum('call @triton_stride_load' in line for line in compiled.asm['ttadapter'].splitlines()))
            row['on_adapter_exactly_equals_off']=adapters[True]==adapters[False]
            def reset(enable):outputs[enable].fill_(-12345.)
            def validate(enable):
                actual=outputs[enable].cpu()
                torch.testing.assert_close(actual[32:32+n],expected,rtol=0,atol=0)
                assert bool((actual[:32]==sentinel).all() and (actual[32+n:]==sentinel).all()),'output guards modified after timing/replay'
            for enable in (False,True):
                for _ in range(10):launchers[enable]()
            torch.npu.synchronize()
            batches,row['timing']=prepare_timed_batches(launchers,True,reset,validate)
            rounds=[]
            for number in range(5):
                order=[('baseline_a',False),('candidate',True),('baseline_b',False)]
                if number%2:order.reverse()
                values={}
                for label,enable in order:
                    start=torch.npu.Event(enable_timing=True);end=torch.npu.Event(enable_timing=True)
                    start.record();batches[enable]();end.record();torch.npu.synchronize()
                    values[label]=start.elapsed_time(end)*1000/100
                rounds.append(values)
            row['rounds_us']=rounds
            ratios=[statistics.mean((r['baseline_a'],r['baseline_b']))/r['candidate'] for r in rounds]
            aa=[abs(r['baseline_a']/r['baseline_b']-1) for r in rounds]
            row.update(paired_speedups=ratios,median_paired_speedup=statistics.median(ratios),
                aa_relative_noise=aa,aa_relative_noise_median=statistics.median(aa),aa_relative_noise_max=max(aa),
                stable_slowdown_signal=all(r['candidate']>max(r['baseline_a'],r['baseline_b']) for r in rounds)
                    and min(1/ratio-1 for ratio in ratios)>max(aa))
            for enable in (False,True):validate(enable)
            torch.testing.assert_close(inp.cpu(),source,rtol=0,atol=0)
            row.update(ok=True,source_unchanged=True,output_guards_unchanged=True)
        except Exception:row.update(ok=False,error=traceback.format_exc())
        records.append(row);after=sha(native.__file__)
        report=dict(preregistration=str(plan_path),preregistration_sha256=sha(plan_path),
            manifest_sha256=manifest_sha(manifest),script_sha256=sha(__file__),dependencies=current_deps,
            native_sha256_before=frozen,native_sha256_after=after,cases_planned=24,cases_completed=len(records),
            scope='Preregistered held-out clamp microbenchmarks only; not end-to-end models.',
            baseline='Same native and inputs; composite Off/On, optimize_dynamic_offset=true in both; Off does not disable the entire structured pass.',rows=records)
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        if not row['ok'] or after!=frozen:return 1
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write-preregistration');p.add_argument('--preregistration');p.add_argument('--out')
    p.add_argument('--expected-native-sha256',default=EXPECTED_NATIVE)
    raise SystemExit(main(p.parse_args()))
