"""Exact same-width multi-splat origin tests; no hardware or range assumptions.

Every source and transformed program is executed against independent modular
integer formulas. Classification records explicit runtime fallback separately.
"""
import argparse, hashlib, json, random, re, subprocess, sys
from pathlib import Path
import numpy as np
import test_composite_linearization as t
from test_segmented_linearization import Case

_evaluator = re.sub(r'    env=\{.*?\}\n    addresses=',
                    '    env=dict(BINDINGS)\n    addresses=',
                    t.evaluator_source, count=1, flags=re.S)
_evaluator = _evaluator.replace('            addresses.append(active.reshape(-1))',
    '            addresses.append(active.reshape(-1))\n            EXECUTED.append(dict(fallback="tts.composite_fallback" in rest, active=int(active.size)))')
_scope = dict(t.reference.__dict__)
exec(_evaluator, _scope)

def wrap(n,bits):
    return (int(n)+(1<<(bits-1)))%(1<<bits)-(1<<(bits-1))
def div(n,d):
    return (abs(int(n))//d)*(1 if n>=0 else -1)

def make(rng,kind,i):
    b=rng.choice([8,16,32,64,128,256,1024]);f=rng.choice([3,5,7,16,31,63,64,65,129]);p=rng.choice([2,3,5,7]);pitch=rng.choice([7,31,129])
    bits=rng.choice([32,64]);target=rng.randrange(0,3*f);family=['quotient_mod','dropped_digit','periodic_gather'][i%3]
    pid=rng.choice([0,1,2,3]);other=['scalar','nan','tensor'][i%3]
    minimum=-(1<<(bits-1));maximum=(1<<(bits-1))-1
    a=target//2;z=target-a;third=0
    if kind=='pid_shift':
        if i in (0,1): b=128;f=63;p=7;pitch=31;bits=32 if i==0 else 64;pid=1;z=64;family='dropped_digit'
        a=pid*b;z=rng.randrange(1,f+2) if i not in (0,1) else z;target=a+z
    elif kind=='negative_component': a=-rng.randrange(1,10000);z=target-a
    elif kind=='wrapped_positive':a=minimum;z=minimum+target
    elif kind=='wrapped_negative':a=maximum;z=rng.randrange(1,b+1)
    elif kind=='tile_overflow':a=maximum-rng.randrange(b);z=0
    elif kind=='three_origins':a=-rng.randrange(1,1000);third=-rng.randrange(1,1000);z=target-a-third
    elif kind=='mixed_width':bits=64;a=(1<<31)-1;z=-a;target=0
    elif kind=='sub_boundary':a=target+rng.randrange(1,1000);z=a-target
    elif kind=='mul_boundary':a=target;z=-2*target;target=0
    origin=wrap(a+z+third,bits)
    if kind in ('mixed_width','sub_boundary','mul_boundary'):origin=target
    x=[]
    for lane in range(b):
        value=wrap(wrap(a+lane,32)+z,64) if kind=='mixed_width' else wrap(wrap(a+lane,bits)-z,bits) if kind=='sub_boundary' else wrap(wrap(wrap(a+lane,bits)*2,bits)+z,bits) if kind=='mul_boundary' else wrap(wrap(wrap(a+lane,bits)+z,bits)+third,bits)
        x.append(value)
    count=rng.choice([0,1,b,b-1,rng.randrange(b+1)])
    low_lane=rng.randrange(count+1)
    if kind=='pid_shift' and i in (0,1):count=b;low_lane=0
    limit=(max(0,origin)+count) if kind not in ('wrapped_negative','tile_overflow') else b
    lower=max(0,origin)+low_lane if kind not in ('wrapped_negative','tile_overflow') else 0
    # All valid addresses are deliberately small; huge/negative wrapped values
    # remain behind real original masks, including tile-overflow fallback.
    valid=np.array([v>=lower and v<limit for v in x],dtype=bool)
    address=np.array([((div(v,f)%p) if v>=0 else div(v,f)-div(div(v,f),p)*p) if family=='quotient_mod' else div(v,f*p)+pitch*(v-div(v,f)*f) if family=='dropped_digit' else (v-div(v,f)*f)+f*div(v,f*p) for v in x],dtype=np.int64)
    fp=f'tensor<{b}xf32>';ty=f'tensor<{b}xi{bits}>';pt=f'tensor<{b}x!tt.ptr<f32>>';bt=f'tensor<{b}xi1>'
    args=[('%p','!tt.ptr<f32>',0),('%length',f'i{bits}',limit),('%first',('i32' if kind=='mixed_width' else f'i{bits}'),a),('%second',f'i{bits}',z)]
    if kind=='three_origins':args.append(('%third',f'i{bits}',third))
    args.append(('%lower_bound',f'i{bits}',lower))
    lines=['module { tt.func public @test('+', '.join(n+': '+typ for n,typ,_ in args)+f') -> {fp} {{', f'%r32 = tt.make_range {{start = 0 : i32, end = {b} : i32}} : tensor<{b}xi32>']
    lane='%r32'
    if bits==64:lines.append(f'%r = arith.extsi %r32 : tensor<{b}xi32> to {ty}');lane='%r'
    first='%first'
    if kind=='pid_shift':
        lines += ['%pid = tt.get_program_id x : i32',f'%block = arith.constant {b} : i32','%pid_offset = arith.muli %pid, %block : i32']
        first='%pid_offset'
        if bits==64:lines.append('%pid_offset64 = arith.extsi %pid_offset : i32 to i64');first='%pid_offset64'
    if kind=='constant_components':
        lines += [f'%const_first = arith.constant {a} : i{bits}', f'%const_second = arith.constant {z} : i{bits}'];first='%const_first';second='%const_second'
    else:second='%second'
    if kind=='mixed_width':
        lines += [f'%first_splat32 = tt.splat %first : i32 -> tensor<{b}xi32>',f'%partial32 = arith.addi %first_splat32, %r32 : tensor<{b}xi32>',f'%partial = arith.extsi %partial32 : tensor<{b}xi32> to {ty}']
    else:lines += [f'%first_splat = tt.splat {first} : i{bits} -> {ty}',f'%partial = arith.addi %first_splat, {lane} : {ty}']
    lines.append(f'%second_splat = tt.splat {second} : i{bits} -> {ty}')
    partial='%partial'
    if kind=='mul_boundary':lines += [f'%two = arith.constant dense<2> : {ty}',f'%scaled = arith.muli %partial, %two : {ty}'];partial='%scaled'
    operation='subi' if kind=='sub_boundary' else 'addi'
    if kind=='three_origins':
        lines += [f'%third_splat = tt.splat %third : i{bits} -> {ty}', f'%combined = arith.addi {partial}, %second_splat : {ty}',f'%x = arith.addi %combined, %third_splat : {ty}']
    else:lines.append(f'%x = arith.{operation} {partial}, %second_splat : {ty}')
    def constant(name,value):lines.append(f'%{name} = arith.constant dense<{value}> : {ty}');return '%'+name
    def binary(name,op,lhs,rhs):lines.append(f'%{name} = arith.{op} {lhs}, {rhs} : {ty}');return '%'+name
    F=constant('f',f);P=constant('period',p);FP=constant('fp',f*p);Pitch=constant('pitch',pitch)
    if family=='quotient_mod':off=binary('offset','remsi',binary('a','divsi','%x',F),P)
    elif family=='dropped_digit':off=binary('offset','addi',binary('a','divsi','%x',FP),binary('weighted','muli',binary('lo','remsi','%x',F),Pitch))
    else:off=binary('offset','addi',binary('lo','remsi','%x',F),binary('weighted','muli',binary('top','divsi','%x',FP),F))
    lines += [f'%limit = tt.splat %length : i{bits} -> {ty}',f'%low = tt.splat %lower_bound : i{bits} -> {ty}',f'%upper = arith.cmpi slt, %x, %limit : {ty}',f'%lower = arith.cmpi sge, %x, %low : {ty}',f'%mask = arith.andi %upper, %lower : {bt}',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, {off} : {pt}, {ty}']
    if i%3==0:
        lines += [f'%looser_low = arith.constant dense<{lower-rng.randrange(8)}> : {ty}',f'%looser_high = arith.constant dense<{limit+rng.randrange(8)}> : {ty}',f'%extra_lower = arith.cmpi sge, %x, %looser_low : {ty}',f'%extra_upper = arith.cmpi slt, %x, %looser_high : {ty}',f'%extra = arith.andi %extra_lower, %extra_upper : {bt}',f'%all_mask = arith.andi %mask, %extra : {bt}']
        mask='%all_mask'
    else:mask='%mask'
    if other=='tensor':
        lines += [f'%rf = arith.sitofp {lane} : {ty} to {fp}',f'%quarter = arith.constant dense<0.25> : {fp}',f'%scaled_other = arith.mulf %rf, %quarter : {fp}',f'%minus = arith.constant dense<-17.0> : {fp}',f'%other = arith.addf %scaled_other, %minus : {fp}'];expected=-17+np.arange(b)*.25
    else:lines.append(f'%other = arith.constant dense<{"0x7FC00000" if other=="nan" else "-17.0"}> : {fp}');expected=np.full(b,np.nan if other=='nan' else -17.)
    lines += [f'%v = tt.load %ptr, {mask}, %other : {pt}',f'tt.return %v : {fp}','} }']
    expected[valid]=t.MEMORY[address[valid]]
    bindings={n:v for n,_,v in args};bindings.update({f'%arg{k}':v for k,(_,_,v) in enumerate(args)})
    case=Case(block=b,bits=bits,program_id=pid)
    return case,'\n'.join(lines),bindings,expected,set(map(int,address[valid]))

def evaluate(ir,case,bindings):
    _scope['BINDINGS']=bindings;_scope['EXECUTED']=[]
    value,address=_scope['numerical_eval'](ir,case)
    return value,address,list(_scope['EXECUTED'])

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'protocol.py').write_text(Path(__file__).read_text());rng=random.Random(2026112601);rows=[]
    kinds=['positive','pid_shift','negative_component','wrapped_positive','wrapped_negative','tile_overflow','constant_components','three_origins','mixed_width','sub_boundary','mul_boundary']
    for kind in kinds:
      for i in range(a.count):
        c,ir,bindings,expected,addresses=make(rng,kind,i)
        row=dict(kind=kind,index=i,bits=c.bits,block=c.block,optimize=a.optimize)
        process=subprocess.run([a.opt,f'--triton-to-structured=optimize-dynamic-offset={a.optimize} enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
        try:
          for label,program in [('source',ir),('transformed',process.stdout)]:
            assert process.returncode==0,process.stderr
            actual,read,executed=evaluate(program,c,bindings)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
            assert set(map(int,read))==addresses,(label,'active address set changed')
          row.update(numerical_ok=True,address_ok=True)
          status='guarded' if 'tts.composite_fallback' in process.stdout else 'full' if t.pointer_is_structured(process.stdout) else 'fallback'
          fallback=any(e['fallback'] for e in executed)
          must_convert=kind in ['positive','pid_shift','negative_component','wrapped_positive','three_origins']
          row.update(status=status,executed_fallback=fallback,required_conversion=must_convert)
          if must_convert:
            assert status!='fallback','core two-origin family retained'
            assert not fallback,'core two-origin origin guard rejected valid modular sum'
          row.update(ok=True,status=status,executed_fallback=fallback)
        except Exception as e:
          row.update(ok=False,error=str(e))
          if 'status' not in row:row['status']='error'
        if not row['ok'] or i<2:
          (out/f'{kind}-{i}.input.mlir').write_text(ir);(out/f'{kind}-{i}.output.mlir').write_text(process.stdout);(out/f'{kind}-{i}.bindings.json').write_text(json.dumps(bindings,indent=2))
        rows.append(row)
      print(kind,{s:sum(r['kind']==kind and r['status']==s for r in rows) for s in ['full','guarded','fallback','error']},flush=True)
    (out/'manifest.json').write_text(json.dumps(dict(seed=2026112601,optimize=a.optimize,opt_sha256=hashlib.sha256(Path(a.opt).read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),count_per_group=a.count),indent=2))
    (out/'report.json').write_text(json.dumps(rows,indent=2));return int(any(not row['ok'] for row in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=100);p.add_argument('--optimize',choices=['true','false'],default='true');sys.exit(main(p.parse_args()))
