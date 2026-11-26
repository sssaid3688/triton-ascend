"""CPU IR regression for one contiguous unique read and saturated-quotient restoration."""
import argparse,collections,hashlib,json,random,re,subprocess,sys,time,traceback
from dataclasses import asdict
from pathlib import Path
import numpy as np
import test_composite_linearization as t

ROOT=Path('/home/oyhj/triton_cann')
DIVISORS=[1,3,7,31,65,130,4096]
MASKS=['none','upper','lower','both','empty','one']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extract_boundary_checks():
    rows=[]
    for shape,indices,expected in [((3,),[0],11),((3,),[2],33),((3,),[-1],None),
            ((3,),[3],None),((3,),[],None),((2,3),[1,2],6),((2,3),[1,3],None),
            ((2,3),[2,0],None),((2,3),[0],None),((),[],7)]:
        typ='tensor<'+('x'.join(map(str,shape))+'x' if shape else '')+'i32>'
        value='[11,22,33]' if shape==(3,) else '[[1,2,3],[4,5,6]]' if shape==(2,3) else '7'
        lines=['module { tt.func @test() -> i32 {',f'%a = arith.constant dense<{value}> : {typ}']
        lines += [f'%i{k} = arith.constant {x} : index' for k,x in enumerate(indices)]
        lines += [f'%v = tensor.extract %a[{", ".join("%i"+str(k) for k in range(len(indices)))}] : {typ}','tt.return %v : i32','} }']
        error=None
        try:got,_=t.numerical_eval('\n'.join(lines),t.Case());assert expected is not None and int(got)==expected
        except AssertionError as exc:
            if expected is not None:raise
            error=str(exc)
        if expected is None and not error:raise AssertionError('Expected invalid extract to fail')
        rows.append(dict(shape=shape,indices=indices,expected=expected,rejected=error is not None))
    return rows

def test_tensor_extract_boundaries():
    assert len(extract_boundary_checks())==10

def make(rng,index):
    d=DIVISORS[index%len(DIVISORS)]
    relation=(index//len(DIVISORS))%8
    blocks=[max(1,d-1),d,d+1,max(1,2*d-1),2*d,2*d+1,128,1024]
    b=blocks[relation];bits=32 if index%2==0 else 64;dynamic=bool((index//2)%2)
    phase=[0,1,d-1,d+1,2*d-1,rng.randrange(3*d+1)][(index//5)%6]
    origin=rng.randrange(4)*d+phase
    q0,q1=origin//d,(origin+b-1)//d;span=q1-q0
    kind=['both','lower','upper'][(index//7)%3]
    bounds=['interior','identity','all_lower','all_upper','one_address'][(index//11)%5]
    if bounds=='interior':lower=q0+span//3;upper=q0+2*span//3
    elif bounds=='identity':lower=max(0,q0-1);upper=q1+1
    elif bounds=='all_lower':lower=q1+1;upper=lower+2
    elif bounds=='all_upper':upper=max(0,q0-1);lower=max(0,upper-2)
    else:lower=upper=q0+span//2
    mask=MASKS[(index//3)%len(MASKS)];other=['scalar','nan','tensor'][index%3]
    if mask=='none':lo,hi=0,b
    elif mask=='upper':lo,hi=0,rng.randrange(b+1)
    elif mask=='lower':lo,hi=rng.randrange(b+1),b
    elif mask=='both':lo=rng.randrange(b+1);hi=rng.randrange(lo,b+1)
    elif mask=='empty':lo=hi=rng.randrange(b+1)
    else:lo=rng.randrange(b);hi=lo+1
    case=t.Case(block=b,divisor=d,shift=origin,operation='div',mask='none',
        valid_count=hi,other=other,bits=bits,dynamic_shift=dynamic)
    ir=case.mlir();ty=f'tensor<{b}xi{bits}>';bt=f'tensor<{b}xi1>'
    additions=[];value='%div'
    if kind in ['both','lower']:
        additions += [f'%clo = arith.constant dense<{lower}> : {ty}',f'%cl = arith.maxsi {value}, %clo : {ty}'];value='%cl'
    if kind in ['both','upper']:
        additions += [f'%chi = arith.constant dense<{upper}> : {ty}',f'%cu = arith.minsi {value}, %chi : {ty}'];value='%cu'
    ir=ir.replace('%ptr = tt.addptr','\n'.join(additions)+'\n%ptr = tt.addptr').replace('%ps, %div :',f'%ps, {value} :')
    if mask!='none':
        additions=[f'%low = arith.constant dense<{origin+lo}> : {ty}',f'%ml = arith.cmpi sge, %x, %low : {ty}',f'%valid = arith.andi %ml, %mlinear : {bt}']
        used='%mlinear' if mask=='upper' else '%ml' if mask=='lower' else '%valid'
        ir=ir.replace('%v = tt.load','\n'.join(additions)+'\n%v = tt.load').replace('%v = tt.load %ptr :',f'%v = tt.load %ptr, {used}, %other :')
    spec=dict(index=index,B=b,D=d,bits=bits,dynamic_origin=dynamic,origin=origin,phase=origin%d,
        clamp_kind=kind,bounds_family=bounds,lower=lower,upper=upper,mask=mask,lo=lo,hi=hi,other=other,
        block_relation='B<D' if b<d else 'B=D' if b==d else 'B=qD' if b%d==0 else 'B=qD+1' if b%d==1 else 'B=qD-1' if b%d==d-1 else 'other')
    return case,ir,spec

def independent_reference(spec):
    b,d,s=spec['B'],spec['D'],spec['origin'];x=s+np.arange(b,dtype=np.int64);addresses=x//d
    if spec['clamp_kind'] in ['both','lower']:addresses=np.maximum(addresses,spec['lower'])
    if spec['clamp_kind'] in ['both','upper']:addresses=np.minimum(addresses,spec['upper'])
    lo,hi=spec['lo'],spec['hi'];active=addresses[lo:hi]
    other=np.arange(b)*.25-17 if spec['other']=='tensor' else np.full(b,np.nan if spec['other']=='nan' else -17.)
    expected=other.copy();expected[lo:hi]=t.MEMORY[active]
    capacity=(b-1+d-1)//d+1
    if spec['clamp_kind']=='both':capacity=min(capacity,spec['upper']-spec['lower']+1)
    assert 1<=capacity<=b
    if d>=b:assert capacity<=2
    assert max(capacity-2,0)*d<b
    unique=np.unique(active);count=len(unique)
    assert count<=capacity
    if count:
        assert np.array_equal(unique,np.arange(unique[0],unique[-1]+1))
        first=int(np.count_nonzero(active==unique[0]));last=int(np.count_nonzero(active==unique[-1])) if count>1 else 0
        middle=max(count-2,0)*d
        assert first+middle+last==hi-lo
        restored=np.repeat(unique[0],first).tolist()+[int(q) for q in unique[1:-1] for _ in range(d)]+np.repeat(unique[-1],last).tolist()
        assert restored==active.tolist()
    else:first=last=middle=0
    return expected,active,dict(unique_capacity=capacity,active_unique_count=count,first_length=first,last_length=last,middle_length=middle)

def traced_evaluator():
    """Add observability/bounds assertions locally; original arithmetic semantics are reused unchanged."""
    namespace=dict(t.reference.__dict__);trace=[]
    def record(op,rest,vals,value,env,name):
        if op not in ['tt.load','tensor.extract','tensor.extract_slice','tensor.insert_slice']:return
        entry=dict(op=op,name=name,shape=list(np.shape(value)))
        if op=='tt.load':
            pointer=np.asarray(vals[0]);mask=np.broadcast_to(vals[1],pointer.shape).astype(bool) if len(vals)>1 else np.ones(pointer.shape,dtype=bool)
            entry.update(capacity=pointer.size,active_addresses=pointer[mask].reshape(-1).astype(int).tolist(),
                fallback='tts.composite_fallback' in rest,composite='tts.composite' in rest)
        elif op=='tensor.extract':entry.update(source=t.reference.SSA.findall(rest)[0],indices=[int(np.asarray(v)) for v in vals[1:]],source_shape=list(np.shape(vals[0])))
        else:
            source=np.asarray(vals[1] if op=='tensor.insert_slice' else vals[0]);slices=t.reference.slice_args(rest,env)
            assert len(slices)==source.ndim,'slice index count/rank mismatch'
            sizes=[];offsets=[]
            for sl,extent in zip(slices,source.shape):
                start,stop,step=sl.start,sl.stop,sl.step
                assert step>0 and 0<=start<=extent and stop>=start,'invalid slice bounds'
                size=len(range(start,stop,step))
                assert not size or start+(size-1)*step<extent,'slice extends beyond carrier'
                sizes.append(size);offsets.append(start)
            entry.update(sizes=sizes,offsets=offsets,composite_piece='tts.composite_piece' in rest)
        trace.append(entry)
    namespace['_trace_record']=record
    code=t.evaluator_source.replace('def numerical_eval(ir,case):','def _traced_eval(ir,case):',1)
    anchor='    raise ValueError("no tt.return")'
    assert code.count(anchor)==1
    code=code.replace(anchor,'        _trace_record(op,rest,vals,env[name],env,name)\n'+anchor)
    exec(code,namespace)
    return namespace['_traced_eval'],trace

def run(args):
    out=Path(args.out).resolve();opt=Path(args.opt).resolve()
    if ROOT not in out.parents:raise ValueError('All output must remain below /home/oyhj/triton_cann')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():raise RuntimeError('Refuse overwriting an existing result')
    (out/'cases').mkdir(exist_ok=True);rng=random.Random(args.seed)
    prior=json.loads((Path(args.replay)/'report.json').read_text()) if args.replay else None
    frozen=prior['compiler_sha256'] if prior else sha(opt)
    if not prior:
        probe=subprocess.run([str(opt),'--version'],text=True,capture_output=True,timeout=args.timeout)
        if probe.returncode:
            (out/'environment-failure.json').write_text(json.dumps(dict(status='environment_failure',compiler=str(opt),compiler_sha256=frozen,stderr=probe.stderr,stdout=probe.stdout,numerical_check='not_run'),indent=2))
            raise RuntimeError('Compiler executable failed startup; see environment-failure.json')
    extracted=extract_boundary_checks();evaluate,trace=traced_evaluator();rows=[];started=time.monotonic()
    for index in range(args.start+args.count):
        case,ir,spec=make(rng,index)
        if index<args.start:continue
        name=f'{index:04d}';folder=out/'cases'/name;folder.mkdir();(folder/'input.mlir').write_text(ir)
        row=dict(case=spec,compiler_ok=False,numerical_check='not_run',address_set_check='not_run',status='not_run')
        try:
            expected,original_addresses=t.numerical_eval(ir,case)
            independent,mathematical_addresses,math_info=independent_reference(spec)
            np.testing.assert_allclose(expected,independent,rtol=0,atol=0,equal_nan=True)
            assert np.array_equal(original_addresses,mathematical_addresses),'original interpreter disagrees with independent lane oracle'
            row.update(math_info)
            if prior:
                from types import SimpleNamespace
                saved=Path(args.replay)/'cases'/name
                assert (saved/'input.mlir').read_text()==ir,'replay source does not match generated original'
                old=json.loads((saved/'case.json').read_text())
                proc=SimpleNamespace(returncode=0 if old['compiler_ok'] else 1,stdout=(saved/'output.mlir').read_text(),stderr=(saved/'stderr.txt').read_text())
            else:
                proc=subprocess.run([str(opt),'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True,timeout=args.timeout)
            (folder/'output.mlir').write_text(proc.stdout);(folder/'stderr.txt').write_text(proc.stderr)
            row['compiler_ok']=proc.returncode==0
            if proc.returncode:row['status']='compile_failure';raise RuntimeError(proc.stderr)
            row['status']='guarded' if 'tts.composite_fallback' in proc.stdout else 'full' if t.pointer_is_structured(proc.stdout) else 'retained'
            row['conversion_status']=row['status']
            trace.clear();actual,reads=evaluate(proc.stdout,case)
            row['numerical_check']='failed';np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True);row['numerical_check']='passed'
            row['address_set_check']='failed';assert set(map(int,reads))==set(map(int,original_addresses)),'active address set changed';row['address_set_check']='passed'
            # Canonicalization can drop the marker on the first insertion.
            # The source family contains no insertions: all executed insertions
            # here belong to compiler-generated restoration.
            loads=[x for x in trace if x['op']=='tt.load'];pieces=[x for x in trace if x['op']=='tensor.insert_slice']
            extracts=[x for x in trace if x['op']=='tensor.extract']
            row.update(executed_load_ops=len(loads),executed_memory_reads=len(reads),executed_fallback=any(x['fallback'] for x in loads),tensor_extract_count=len(extracts),restoration_piece_sizes=[x['sizes'] for x in pieces])
            spans=[x for x in loads if x['composite'] and not x['fallback'] and any(e['source']==x['name'] for e in extracts)]
            row['saturated_span_observed']=bool(spans)
            if spans:
                assert len(spans)==len(loads)==1,'saturated span should execute one global read'
                span=spans[0]
                row['emitted_unique_capacity']=span['capacity']
                row['capacity_budget_check']='passed' if span['capacity']<=row['unique_capacity'] else 'failed'
                assert max(span['capacity']-2,0)*spec['D']<spec['B'],'middle carrier exceeds tile capacity'
                assert span['active_addresses']==sorted(set(map(int,original_addresses))),'unique span should read each active address once in order'
                assert all(len(x['sizes'])==1 for x in pieces),'unexpected restoration rank'
                restored=[i for p in pieces for i in range(p['offsets'][0],p['offsets'][0]+p['sizes'][0])]
                direct_full_splat=not pieces and row['active_unique_count']==1 and spec['lo']==0 and spec['hi']==spec['B']
                assert direct_full_splat or restored==list(range(spec['lo'],spec['hi'])),'restoration pieces do not exactly partition active lanes'
                lengths=[x['sizes'][0] for x in pieces]
                if len(lengths)==3:assert lengths==[row['first_length'],row['middle_length'],row['last_length']],'first/middle/last restoration lengths differ'
                elif len(lengths)==2:assert lengths==[row['first_length'],row['last_length']],'first/last restoration lengths differ'
                row['restoration_invariant_check']='passed'
            row['ok']=True
            if row.get('capacity_budget_check')=='failed':row.update(ok=False,status='capacity_budget_failure')
        except subprocess.TimeoutExpired as exc:row.update(ok=False,status='compile_timeout',error=str(exc))
        except Exception as exc:
            row['ok']=False;row['error']=traceback.format_exc()
            if row['status']=='not_run':row['status']='oracle_failure'
            elif row['compiler_ok'] and row['numerical_check']=='not_run':row['status']='interpreter_or_bounds_failure'
            elif row['numerical_check']=='failed':row['status']='numerical_failure'
            elif row['address_set_check']=='failed':row['status']='address_set_failure'
            elif row['compiler_ok']:row['status']='restoration_invariant_failure'
        (folder/'case.json').write_text(json.dumps(row,indent=2));rows.append(row)
        if not row['ok']:print('FAILED',name,row['status'],row.get('error','unique carrier exceeds proven clamp capacity').splitlines()[-1],flush=True)
        if len(rows)%50==0:print('PROGRESS',len(rows),dict(collections.Counter(r['status'] for r in rows)),flush=True)
    unchanged=prior['compiler_unchanged'] if prior else sha(opt)==frozen
    report=dict(schema_version=1,ok=unchanged and all(r['ok'] for r in rows),seed=args.seed,compiler=str(opt),compiler_sha256=frozen,compiler_unchanged=unchanged,
        scope='CPU original-IR/output-IR interpretation plus independent lane/address oracle; no backend or NPU performance claim',
        reference_path=t.reference.__file__,reference_sha256=sha(t.reference.__file__),script_sha256=sha(__file__),extract_boundary_checks=extracted,
        count=len(rows),compiler_invoked=not bool(prior),replay_source=args.replay,
        status_counts=dict(collections.Counter(r['status'] for r in rows)),conversion_counts=dict(collections.Counter(r.get('conversion_status','not_run') for r in rows)),
        numerical_failures=sum(r['numerical_check']=='failed' for r in rows),address_set_failures=sum(r['address_set_check']=='failed' for r in rows),
        saturated_span_cases=sum(r.get('saturated_span_observed',False) for r in rows),
        coverage={key:dict(collections.Counter(str(r['case'][key]) for r in rows)) for key in ['D','bits','dynamic_origin','clamp_kind','mask','other','block_relation']},elapsed_s=time.monotonic()-started,rows=rows)
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['rows','extract_boundary_checks']},indent=2),flush=True)
    return int(not report['ok'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--opt',required=True);p.add_argument('--out',required=True)
    p.add_argument('--count',type=int,default=1000);p.add_argument('--start',type=int,default=0);p.add_argument('--seed',type=int,default=59420261126);p.add_argument('--timeout',type=int,default=120)
    p.add_argument('--replay',help='Revalidate saved IR only, without invoking the compiler; input text must match exactly.')
    raise SystemExit(run(p.parse_args()))
