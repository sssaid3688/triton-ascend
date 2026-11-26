"""Independent exact-address/value tests of hierarchical periodic layouts.

The generated families vary radix, tile, phase, coefficients, width, mask and
other. They include model expressions as algebraic families, not named models.
"""
import argparse,json,random,subprocess,sys
from pathlib import Path
import numpy as np
import test_composite_linearization as t
from test_segmented_linearization import Case

def make(rng, family, i):
    b=rng.choice([8,16,32,64,128,256,1024]); f=rng.choice([3,5,7,16,31,64,65,129])
    p=rng.choice([2,3,5,7]);q=rng.choice([3,5,9]);pitch=rng.choice([7,31,129])
    shift=rng.randrange(0,3*f*p);count=rng.choice([0,1,b,b-1,rng.randrange(b+1)])
    low=rng.randrange(count+1);bits=rng.choice([32,64]);dynamic=i%2==0
    c=Case(block=b,shift=shift,valid_count=count,bits=bits,dynamic_shift=dynamic,other=['scalar','nan','tensor'][i%3])
    ty=f'tensor<{b}xi{bits}>';fp=f'tensor<{b}xf32>';pt=f'tensor<{b}x!tt.ptr<f32>>';bt=f'tensor<{b}xi1>'
    lines=[f'module {{ tt.func public @test(%p: !tt.ptr<f32>, %length: i{bits}'+(f', %shift: i{bits}' if dynamic else '')+f') -> {fp} {{']
    if not dynamic:lines += [f'%shift = arith.constant {shift} : i{bits}']
    lines += [f'%r32 = tt.make_range {{start = 0 : i32, end = {b} : i32}} : tensor<{b}xi32>']
    lane='%r32'
    if bits==64:lines += [f'%r = arith.extsi %r32 : tensor<{b}xi32> to {ty}'];lane='%r'
    lines += [f'%s = tt.splat %shift : i{bits} -> {ty}',f'%x = arith.addi %s, {lane} : {ty}']
    def cn(name,v):lines.append(f'%{name} = arith.constant dense<{v}> : {ty}');return '%'+name
    def binary(name,op,a,z):lines.append(f'%{name} = arith.{op} {a}, {z} : {ty}');return '%'+name
    F=cn('f',f);P=cn('period',p);FP=cn('fp',f*p);Q=cn('q',q);FPQ=cn('fpq',f*p*q);Pitch=cn('pitch',pitch)
    x=shift+np.arange(b,dtype=np.int64)
    if family=='quotient_mod':
        off=binary('offset','remsi',binary('a','divsi','%x',F),P);address=(x//f)%p
    elif family=='dropped_digit':
        off=binary('offset','addi',binary('a','divsi','%x',FP),binary('weighted','muli',binary('lo','remsi','%x',F),Pitch));address=x//(f*p)+pitch*(x%f)
    elif family=='periodic_gather':
        off=binary('offset','addi',binary('lo','remsi','%x',F),binary('weighted','muli',binary('top','divsi','%x',FP),F));address=x%f+f*(x//(f*p))
    elif family=='permutation':
        lo=binary('lo','remsi','%x',F);mid=binary('mid','remsi',binary('a','divsi','%x',F),P);high=binary('hi','divsi','%x',FP)
        off=binary('offset','addi',binary('first','addi',lo,binary('wh','muli',high,F)),binary('wm','muli',mid,cn('fq',f*q)));address=x%f+f*(x//(f*p))+f*q*((x//f)%p)
    elif family=='reverse_digit':
        lo=binary('lo','remsi','%x',F);base=cn('bias',f-1)
        off=binary('offset','addi',binary('rev','subi',base,lo),binary('weighted','muli',binary('top','divsi','%x',FP),F));address=f-1-x%f+f*(x//(f*p))
    else:
        off=binary('offset','divsi','%x',F);address=x//f
    lines += [f'%limit = tt.splat %length : i{bits} -> {ty}',f'%low = arith.constant dense<{shift+low}> : {ty}',f'%upper_mask = arith.cmpi slt, %x, %limit : {ty}',f'%lower_mask = arith.cmpi sge, %x, %low : {ty}',f'%mask = arith.andi %upper_mask, %lower_mask : {bt}',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, {off} : {pt}, {ty}']
    if c.other=='tensor':
        lines += [f'%rf = arith.sitofp {lane} : {ty} to {fp}',f'%quarter = arith.constant dense<0.25> : {fp}',f'%scaled = arith.mulf %rf, %quarter : {fp}',f'%minus = arith.constant dense<-17.0> : {fp}',f'%other = arith.addf %scaled, %minus : {fp}'];other=-17+np.arange(b)*.25
    else:
        lines += [f'%other = arith.constant dense<{"0x7FC00000" if c.other=="nan" else "-17.0"}> : {fp}'];other=np.nan if c.other=='nan' else -17
    lines += [f'%v = tt.load %ptr, %mask, %other : {pt}',f'tt.return %v : {fp}','} }']
    mask=(np.arange(b)>=low)&(np.arange(b)<count)
    return c,'\n'.join(lines),np.where(mask,t.MEMORY[address],other),set(map(int,address[mask]))

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rng=random.Random(20261126);rows=[]
    for family in ['quotient_mod','dropped_digit','periodic_gather','permutation','reverse_digit','quotient']:
      for i in range(a.count):
        c,ir,expected,addresses=make(rng,family,i);row=dict(family=family,index=i)
        p=subprocess.run([a.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
        try:
          assert p.returncode==0,p.stderr
          actual,read=t.numerical_eval(p.stdout,c)
          np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
          assert set(map(int,read))==addresses,'active address set changed'
          row.update(ok=True,status='guarded' if 'tts.composite_fallback' in p.stdout else 'full' if t.pointer_is_structured(p.stdout) else 'fallback')
        except Exception as e:row.update(ok=False,status='error',error=str(e))
        if not row['ok'] or i<3:
          (out/f'{family}-{i}.input.mlir').write_text(ir);(out/f'{family}-{i}.output.mlir').write_text(p.stdout)
        rows.append(row)
      print(family,{s:sum(r['family']==family and r['status']==s for r in rows) for s in ['full','guarded','fallback','error']},flush=True)
    (out/'report.json').write_text(json.dumps(rows,indent=2));return int(any(not r['ok'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=200);sys.exit(main(p.parse_args()))
