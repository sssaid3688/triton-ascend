"""Independent cost-policy regressions, preserving pre-cost On/Off artifacts.

Run on the host CPU only. The interpreter checks addresses, active read sets,
result order and exact representable f32/bf16 values; it is not an NPU test.
Cost fallback is a separate classification and never counted as SIMD success.
"""
import argparse
import hashlib
import json
import random
import math
import re
import subprocess
from pathlib import Path
import numpy as np
import test_composite_linearization as t
import test_segmented_linearization as reference
from test_segmented_linearization import Case
import test_saturated_span as span_checks

# Exact 94 original inputs; only the clamp policy assertion evolves.
ORIGINAL_INPUTS_SHA256="ffe0d11da00b305f8a22f3b054a18d82a750103d02885566611cf5fd086ef993"


def cases():
    rows=[]
    def add(name,expect,**kwargs):
        spec=dict(name=name,expect=expect,family='dropped',block=128,d=63,
                  period=7,pitch=31,row_pitch=9,phase=64,dynamic=True,
                  dynamic_upper=True,lower=None,upper=None,dtype='f32',bits=64,
                  clamp_lo=4,clamp_hi=10)
        spec.update(kwargs);rows.append(spec)
    for dtype in ('f32','bf16'):
      for d,p,pitch,phase in ((7,5,3,1),(31,3,7,30),(63,7,31,64),(65,5,11,64),(129,5,7,386),(4096,2,129,1)):
        b=32 if d==7 else 64 if d==31 else 128
        add(f'{dtype}-dynamic-strided-{d}', 'cost_fallback',dtype=dtype,d=d,period=p,pitch=pitch,phase=phase,block=b)
      for dynamic in (False,True):
        add(f'{dtype}-contiguous-{dynamic}','unchanged',family='contiguous',dtype=dtype,
            d=7,period=3,block=128,phase=1,dynamic=dynamic,dynamic_upper=dynamic)
        add(f'{dtype}-scalar-{dynamic}','unchanged',family='scalar',dtype=dtype,
            d=65,period=3,block=64,phase=64,dynamic=dynamic,dynamic_upper=dynamic)
      add(f'{dtype}-static-single-strided','unchanged',dtype=dtype,d=129,period=5,
          block=32,phase=10,dynamic=False,dynamic_upper=False)
      add(f'{dtype}-static-empty','unchanged',dtype=dtype,phase=64,
          dynamic=False,dynamic_upper=False,lower=80,upper=80)
      add(f'{dtype}-static-only-one-strided-lane','unchanged',dtype=dtype,
          dynamic=False,dynamic_upper=False,lower=66,upper=67)
      elems=8 if dtype=='f32' else 16
      for span in (elems-1,elems,elems+1):
        for dynamic in (False,True):
          add(f'{dtype}-clamp-{span}-origin-{dynamic}',
              'cost_fallback' if span<elems else 'unchanged',family='clamp',dtype=dtype,
              phase=1,d=7,clamp_lo=4,clamp_hi=4+span-1,
              dynamic=dynamic,dynamic_upper=dynamic)
      add(f'{dtype}-clamp-static-single-middle','unchanged',family='clamp',dtype=dtype,
          block=4,phase=5,d=1,clamp_lo=4,clamp_hi=10,dynamic=False,dynamic_upper=False)
      add(f'{dtype}-clamp-static-single-edge','unchanged',family='clamp',dtype=dtype,
          block=32,phase=0,d=7,clamp_lo=20,clamp_hi=26,dynamic=False,dynamic_upper=False)
      add(f'{dtype}-clamp-single-address','unchanged',family='clamp',dtype=dtype,
          clamp_lo=4,clamp_hi=4,d=7,phase=1)
    # Rectangular path: two nonunit axes; all bounds/origins are compile-time.
    for low,high,expect,label,row_pitch in (
        (0,64,'cost_fallback','multi',9),
        (8,16,'unchanged','one-full-row',9),
        (9,14,'unchanged','one-edge',9),
        (9,18,'cost_fallback','two-edges',9),
        (16,32,'cost_fallback','unit-row-but-single-row-per-piece',1),
        (8,40,'unchanged','actual-contiguous-row-axis',1),
        (7,7,'unchanged','empty',9),
        (7,8,'unchanged','scalar-edge',9),
        (0,64,'cost_fallback','negative-row-axis',-2)):
      add('rect-'+label,expect,family='rect',d=8,period=3,pitch=3,
          row_pitch=row_pitch,block=64,phase=0,dynamic=False,dynamic_upper=False,
          lower=low,upper=high)
    add('rect-i64-endpoints-wide','cost_fallback',family='rect',d=8,period=3,pitch=3,
        block=64,phase=(1<<63)-64,dynamic=False,dynamic_upper=False,
        lower=-(1<<63),upper=(1<<63)-1)
    # The pre-cost compiler already retains the extreme-origin expression.
    # Keep its exact IR as a safety contract, not a new cost-policy success.
    rows[-1]['expect']='retained_unchanged'
    add('rect-wide-mask-bounds','cost_fallback',family='rect',d=8,period=3,pitch=3,
        block=64,phase=104,dynamic=False,dynamic_upper=False,
        lower=-(1<<63),upper=(1<<63)-1)
    add('hier-static-crossing','cost_fallback',d=63,period=7,pitch=31,
        block=128,phase=1,dynamic=False,dynamic_upper=False)
    add('hier-static-mask-excludes-contiguous-body','cost_fallback',d=3,period=2,
        pitch=5,block=64,phase=0,dynamic=False,dynamic_upper=False,lower=1,upper=5)
    add('clamp-wide-span','unchanged',family='clamp',d=7,phase=0,
        clamp_lo=-(1<<63),clamp_hi=(1<<63)-1)
    rng=random.Random(5941126)
    for i in range(36):
      d=rng.choice([3,5,7,11,17,31,33,63,65,129]);period=rng.choice([2,3,5,7])
      valid=[b for b in (8,16,32,64,128) if b<d*period]
      if not valid:continue
      b=rng.choice(valid);phase=rng.randrange(1,3*d*period)
      contiguous=bool(i%3==0)
      add(f'random-{i:02d}','unchanged' if contiguous else 'cost_fallback',
          family='contiguous' if contiguous else 'dropped',block=b,d=d,period=period,
          phase=phase,pitch=rng.choice([2,5,13,31]),bits=rng.choice([32,64]),
          dtype=rng.choice(['f32','bf16']))
    return rows


def make(s):
    b=s['block'];bits=s['bits'];dtype=s['dtype'];phase=s['phase']
    low=phase if s['lower'] is None else s['lower']
    upper=phase+b if s['upper'] is None else s['upper']
    c=Case(block=b,bits=bits,shift=phase,valid_count=upper-phase,dynamic_shift=s['dynamic'])
    ty=f'tensor<{b}xi{bits}>';fp=f'tensor<{b}x{dtype}>';pt=f'tensor<{b}x!tt.ptr<{dtype}>>';bt=f'tensor<{b}xi1>'
    args=f'%p: !tt.ptr<{dtype}>, %length: i{bits}'+(f', %shift: i{bits}' if s['dynamic'] else '')
    lines=[f'module {{ tt.func public @test({args}) -> {fp} {{',
           f'%r32 = tt.make_range {{start = 0 : i32, end = {b} : i32}} : tensor<{b}xi32>']
    lane='%r32'
    if bits==64:
        lines.append(f'%r = arith.extsi %r32 : tensor<{b}xi32> to {ty}');lane='%r'
    if s['dynamic']:lines.append(f'%origin = tt.splat %shift : i{bits} -> {ty}')
    else:lines.append(f'%origin = arith.constant dense<{phase}> : {ty}')
    lines.append(f'%x = arith.addi %origin, {lane} : {ty}')
    def cn(name,v):lines.append(f'%{name} = arith.constant dense<{v}> : {ty}');return '%'+name
    def op(name,kind,a,z):lines.append(f'%{name} = arith.{kind} {a}, {z} : {ty}');return '%'+name
    d=cn('d',s['d']);period=cn('period',s['period']);dp=cn('dp',s['d']*s['period'])
    x=np.arange(b,dtype=object)+phase
    if s['family'] in ('dropped','contiguous'):
        pitch=1 if s['family']=='contiguous' else s['pitch']
        high_weight=s['d'] if s['family']=='contiguous' else 1
        a=op('remainder','remsi','%x',d)
        lo=op('low_weighted','muli',a,cn('pitch',pitch))
        high=op('high','divsi','%x',dp)
        top=op('high_weighted','muli',high,cn('high_weight',high_weight))
        offset=op('offset','addi',lo,top)
        addresses=pitch*(x%s['d'])+high_weight*(x//(s['d']*s['period']))
    elif s['family']=='scalar':
        offset=op('offset','remsi',op('quotient','divsi','%x',d),period)
        addresses=(x//s['d'])%s['period']
    elif s['family']=='rect':
        a=op('remainder','remsi','%x',d)
        lo=op('low_weighted','muli',a,cn('pitch',s['pitch']))
        digit=op('digit','remsi',op('quotient','divsi','%x',d),period)
        high=op('high_weighted','muli',digit,cn('row_pitch',s['row_pitch']))
        offset=op('offset','addi',op('sum','addi',lo,high),cn('bias',32))
        addresses=32+s['pitch']*(x%s['d'])+s['row_pitch']*((x//s['d'])%s['period'])
    else:
        q=op('quotient','divsi','%x',d)
        a=op('bounded_lo','maxsi',q,cn('clamp_lo',s['clamp_lo']))
        offset=op('offset','minsi',a,cn('clamp_hi',s['clamp_hi']))
        addresses=np.minimum(np.maximum(x//s['d'],s['clamp_lo']),s['clamp_hi'])
    lo=cn('lo',low)
    if s['dynamic_upper']:lines.append(f'%limit = tt.splat %length : i{bits} -> {ty}')
    else:cn('limit',upper)
    lines.extend([f'%lower_mask = arith.cmpi sge, %x, {lo} : {ty}',
        f'%upper_mask = arith.cmpi slt, %x, %limit : {ty}',
        f'%mask = arith.andi %lower_mask, %upper_mask : {bt}',
        f'%ps = tt.splat %p : !tt.ptr<{dtype}> -> {pt}',
        f'%ptr = tt.addptr %ps, {offset} : {pt}, {ty}',
        f'%other = arith.constant dense<-17.0> : {fp}',
        f'%result = tt.load %ptr, %mask, %other : {pt}',f'tt.return %result : {fp}','} }'])
    mask=np.asarray((x>=low)&(x<upper),dtype=bool)
    addresses=np.asarray(addresses,dtype=np.int64)
    assert np.all(addresses[mask]>=0) and np.all(addresses[mask]<len(reference.MEMORY))
    expected=np.full(b,-17.,dtype=np.float32);expected[mask]=reference.MEMORY[addresses[mask]]
    return c,'\n'.join(lines)+'\n',expected,set(map(int,addresses[mask]))


def convert(opt,ir,enabled):
    p=subprocess.run([str(opt),'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization='+str(enabled).lower(),
                      '--canonicalize','--cse'],input=ir,text=True,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-4000:])
    return p.stdout


def classify(ir):
    if 'tt.load' not in ir:return 'empty'
    if 'tts.composite_fallback' in ir:
        return 'guarded' if 'scf.if' in ir else 'retained_fallback'
    return 'structured' if t.pointer_is_structured(ir) else 'retained'


def check(ir,case,expected,legal,dtype):
    # Values are integers in [-125,125], exactly representable in both dtypes.
    # Normalize only the type spelling for the established address interpreter.
    evaluable=ir.replace('bf16','f32') if dtype=='bf16' else ir
    actual,reads=t.numerical_eval(evaluable,case)
    np.testing.assert_array_equal(actual,expected)
    assert set(map(int,reads))==legal,'active address set changed'


def check_single_span(ir,case,spec,expected,legal):
    """Prove a changed clamp candidate executes one exact unique-address read.

    Original fallback loads are counted separately; executing only that branch
    is never accepted as conversion. Capacity is checked both mathematically
    and against the actual load/restore carriers, without a transfer-byte rule.
    """
    b,d=spec['block'],spec['d']
    capacity=min((b-1)//d+bool((b-1)%d)+1,
                 spec['clamp_hi']-spec['clamp_lo']+1)
    assert 1<=capacity<=b
    assert max(capacity-2,0)*d<b
    if d>=b:assert capacity<=2
    candidates=[line for line in ir.splitlines()
                if re.search(r'\btt\.load\b',line) and 'tts.composite_fallback' not in line]
    assert len(candidates)==1,'changed clamp must contain exactly one candidate GM load'
    assert re.search(r'\btts\.composite\b',candidates[0]),'original/indirect load is not a new clamp candidate'
    evaluate,trace=span_checks.traced_evaluator()
    actual,reads=evaluate(ir.replace('bf16','f32') if spec['dtype']=='bf16' else ir,case)
    np.testing.assert_array_equal(actual,expected)
    loads=[entry for entry in trace if entry['op']=='tt.load']
    assert not any(entry['fallback'] for entry in loads),'nominal clamp executed original fallback'
    assert len(loads)==1,'nonempty clamp must execute exactly one GM load'
    load=loads[0]
    assert load['composite'] and not load['fallback'],'retained expression is not conversion'
    assert load['capacity']<=capacity,'unique load carrier exceeds phase/span bound'
    unique=sorted(legal)
    assert load['active_addresses']==unique,'candidate must read each active unique address exactly once, in order'
    assert list(map(int,reads))==unique,'additional GM reads occurred'
    all_shapes=[math.prod(int(x) for x in match.rstrip('x').split('x'))
                for match in re.findall(r'\btensor<((?:\d+x)+)',ir)]
    assert all(size<=b for size in all_shapes),'fixed tensor carrier exceeds original tile'
    pieces=[entry for entry in trace if entry['op']=='tensor.insert_slice']
    assert len(pieces)<=3,'too many restoration fragments'
    low=spec['phase'] if spec['lower'] is None else spec['lower']
    high=spec['phase']+b if spec['upper'] is None else spec['upper']
    active_lanes=[i for i in range(b) if low<=spec['phase']+i<high]
    restored=[]
    for piece in pieces:
        assert len(piece['sizes'])==1 and 0<=piece['sizes'][0]<=b
        restored.extend(range(piece['offsets'][0],piece['offsets'][0]+piece['sizes'][0]))
    # A canonical singleton may become a direct full splat/other select.
    assert restored==active_lanes or (not pieces and len(unique)==1),'restoration does not partition active lanes exactly'
    return dict(candidate_static_load_ops=len(candidates),original_fallback_static_load_ops=sum('tt.load' in line and 'tts.composite_fallback' in line for line in ir.splitlines()),
        executed_load_ops=len(loads),executed_fallback=False,active_unique_count=len(unique),unique_capacity_bound=capacity,
        emitted_unique_capacity=load['capacity'],middle_capacity_bound=max(capacity-2,0)*d,
        max_fixed_tensor_elements=max(all_shapes,default=0),restoration_piece_sizes=[entry['sizes'] for entry in pieces],
        single_gm_read_check='passed',exact_unique_address_check='passed',carrier_budget_check='passed',restoration_partition_check='passed',
        counted_conversion=True,scope='structured frontend and executed nominal CPU path; no downstream copy or SIMD/performance claim')


def main(a):
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise RuntimeError('Refuse overwriting an existing report')
    reference.MEMORY=(np.arange(262144,dtype=np.int64)%251-125).astype(np.float32)
    t.MEMORY=reference.MEMORY
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    all_cases=cases()
    inputs=[dict(name=spec['name'],source_sha256=hashlib.sha256(make(spec)[1].encode()).hexdigest()) for spec in all_cases]
    inputs_sha=hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert len(inputs)==94 and inputs_sha==ORIGINAL_INPUTS_SHA256,'Original 94 input sources changed'
    frozen_reference=sha(a.reference_opt);frozen_candidate=None if a.reference_only else sha(a.opt)
    rows=[]
    for spec in all_cases:
        folder=out/spec['name'];folder.mkdir(exist_ok=True)
        row=dict(case=spec)
        try:
            c,source,expected,legal=make(spec);(folder/'source.mlir').write_text(source)
            versions={}
            for label,opt,enabled in [('old_off',a.reference_opt,False),('old_on',a.reference_opt,True)]+(
                [] if a.reference_only else [('new_off',a.opt,False),('new_on',a.opt,True)]):
                ir=convert(opt,source,enabled);(folder/(label+'.mlir')).write_text(ir)
                check(ir,c,expected,legal,spec['dtype'])
                versions[label]=ir
            row['classifications']={k:classify(v) for k,v in versions.items()}
            row['old_on_changes_ir']=versions['old_on']!=versions['old_off']
            row['all_versions_numerical_and_address_ok']=True
            if not a.reference_only:
                assert versions['new_off']==versions['old_off'],'Off IR changed'
                if spec['family']=='clamp':
                    if versions['new_on']==versions['old_on']:
                        row['policy_result']='clamp_existing_unchanged'
                        row['counted_single_span_candidate']=False
                    else:
                        assert versions['new_on']!=versions['new_off'],'changed clamp only retained the original expression'
                        row['single_span_evidence']=check_single_span(versions['new_on'],c,spec,expected,legal)
                        row['policy_result']='clamp_single_span'
                        row['counted_single_span_candidate']=True
                elif spec['expect']=='cost_fallback':
                    if row['classifications']['old_on']=='retained_fallback':
                        # A statically false original guard can leave only its
                        # original fallback load (and remove a redundant clamp).
                        # Such a case has no candidate left to reject. Preserve
                        # it or return exact Off; never count it as new coverage.
                        assert versions['new_on'] in (versions['old_on'],versions['new_off'])
                        assert row['classifications']['new_on'] in ('retained','retained_fallback')
                        row['policy_result']='preexisting_fallback'
                    else:
                        assert versions['new_on']==versions['new_off'],'cost-rejected candidate still rewrites IR'
                        assert versions['old_on']!=versions['old_off'],'reference did not exercise prior candidate'
                        row['policy_result']='cost_fallback'
                else:
                    assert versions['new_on']==versions['old_on'],'eligible candidate changed or was rejected'
                    if spec['expect']=='retained_unchanged':
                        assert row['classifications']['old_on'] in ('retained','retained_fallback')
                        row['policy_result']='preexisting_fallback'
                    else:row['policy_result']='eligible_unchanged'
            row['ok']=True
        except Exception as exc:row.update(ok=False,error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
        (out/'report.json').write_text(json.dumps(dict(reference_only=a.reference_only,
            schema_version=2,reference_opt=str(a.reference_opt),reference_opt_sha256=frozen_reference,
            candidate_opt=None if a.reference_only else str(a.opt),
            candidate_opt_sha256=frozen_candidate,
            original_input_count=len(inputs),original_inputs_sha256=inputs_sha,
            nonclamp_policy='Unchanged strict original On/Off expectations; exact Off text preserved for all 94 cases',
            clamp_policy='Changed On must execute one exact unique-address candidate GM read with bounded carriers; no 32-byte fallback requirement',
            script_sha256=sha(__file__),span_checks_path=span_checks.__file__,span_checks_sha256=sha(span_checks.__file__),
            scope='CPU IR address/value and exact On/Off policy tests; not device numerical or performance validation.',
            rows=rows),indent=2)+'\n')
        print(json.dumps(dict(name=spec['name'],**{k:v for k,v in row.items() if k!='case'})),flush=True)
    compiler_unchanged=sha(a.reference_opt)==frozen_reference and (a.reference_only or sha(a.opt)==frozen_candidate)
    saved=json.loads((out/'report.json').read_text());saved['compiler_unchanged']=compiler_unchanged;saved['ok']=compiler_unchanged and all(row['ok'] for row in rows);(out/'report.json').write_text(json.dumps(saved,indent=2)+'\n')
    return int(not saved['ok'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--opt');p.add_argument('--reference-opt',required=True)
    p.add_argument('--out',required=True);p.add_argument('--reference-only',action='store_true')
    a=p.parse_args()
    if not a.reference_only and not a.opt:p.error('--opt is required unless --reference-only')
    raise SystemExit(main(a))
