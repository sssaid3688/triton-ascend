"""Compatibility, idempotence, signed bounds and conservative fallback gates."""
import argparse,json,random,re,shlex,subprocess,sys
from pathlib import Path
import numpy as np
import test_composite_linearization as t
from test_segmented_linearization import Case

def run(opt,ir,enable=True):
    p=subprocess.run([str(opt),'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization='+str(enable).lower(),'--canonicalize','--cse'],input=ir,text=True,capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr[-3000:])
    return p.stdout

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    def test(name,fn):
        if a.only and a.only!=name:return
        try: detail=fn();row=dict(name=name,ok=True,detail=detail)
        except Exception as e:row=dict(name=name,ok=False,error=str(e))
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'report.json').write_text(json.dumps(rows,indent=2))
    def aligned():
        count=0;eliminated_empty=0
        for b in [32,64,128,256]:
          for d in [1,2,4,8,16,32]:
           for s in [0,d,3*d]:
            for operation in ['div','rem','packed']:
             for mask in ['none','linear','combined','quotient']:
              c=Case(block=b,divisor=d,shift=s,operation=operation,mask=mask)
              ir=c.mlir();off=run(a.opt,ir,False);on=run(a.opt,ir)
              if on!=off:
                # A statically empty access can disappear. Every nonempty
                # aligned access must retain exactly the same normalized IR.
                _,legal=c.expected()
                assert not len(legal),f'new flag changed nonempty aligned IR: {c.name}'
                assert not any(x in on for x in ['tt.load','tt.store','scf.if','tensor.insert_slice']),c.name
                actual,_=t.numerical_eval(on,c);expected,_=c.expected()
                np.testing.assert_array_equal(actual,expected)
                eliminated_empty+=1
              old=subprocess.run([str(a.baseline),'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false','--canonicalize','--cse'],input=ir,text=True,capture_output=True)
              if old.returncode or old.stdout!=off:raise AssertionError(f'baseline changed aligned IR: {c.name}')
              count+=1
        return dict(cases=count,exact_same_normalized_ir=count-eliminated_empty,statically_empty_access_eliminated=eliminated_empty,no_added_operations=True)
    test('aligned_baseline_off_on',aligned)
    def idempotence():
        rng=random.Random(594);count=0
        for generate in [t.clamp_case,t.radix_case,t.mask_case,t.mask3_case,t.radix_tail_case,t.transpose_case]:
          for i in range(50):
            c,ir,expected,legal=generate(rng,i);first=run(a.opt,ir);second=run(a.opt,first)
            if first!=second:
                (out/f'idempotence-{count}.first.mlir').write_text(first);(out/f'idempotence-{count}.second.mlir').write_text(second)
                raise AssertionError(f'pass changed on repeat: {generate.__name__} {i}')
            count+=1
        return dict(cases=count)
    test('idempotence',idempotence)
    def signed_edges():
        count=0
        for bits in [32,64]:
          maximum=(1<<(bits-1))-1
          for shift in [-maximum-1,-17,-1,0,1,maximum-64,maximum-15,maximum-7,maximum]:
           for valid in [0,1,7,16]:
            c=Case(block=16,divisor=7,shift=shift,operation='div',mask='linear',valid_count=valid,bits=bits,dynamic_shift=True,other='tensor')
            ir=c.mlir();ty=f'tensor<16xi{bits}>'
            ir=ir.replace('%ptr = tt.addptr',f'%clo = arith.constant dense<0> : {ty}\n%chi = arith.constant dense<15> : {ty}\n%l = arith.maxsi %div, %clo : {ty}\n%clamp = arith.minsi %l, %chi : {ty}\n%ptr = tt.addptr').replace('%ps, %div :','%ps, %clamp :')
            # Make the mask bound a wrapped integer constant, not a Python
            # out-of-range pseudo argument in the reference interpreter.
            bound=int(t.wrap_integer(shift+valid,bits))
            ir=ir.replace(f'%limit = tt.splat %length : i{bits} -> {ty}',f'%limit = arith.constant dense<{bound}> : {ty}')
            result=run(a.opt,ir);actual,addresses=t.numerical_eval(result,c)
            x=t.wrap_integer(np.arange(16,dtype=object)+shift,bits)
            address=np.clip(t.exact_div(x,7),0,15);mask=x<bound
            expected=np.where(mask,t.MEMORY[address],-17+np.arange(16)*.25)
            np.testing.assert_array_equal(actual,expected)
            assert set(map(int,addresses))<=set(map(int,address[mask]))
            count+=1
        return dict(cases=count)
    test('signed_extremes_and_wrapping_fallback',signed_edges)
    def huge_periods():
        count=0;maximum=(1<<63)-1
        for block in [8,16,32]:
          for delta in [1,2,3,4,5,9]:
            divisor=maximum-delta;shift=maximum-block+1
            c=Case(block=block,divisor=3,shift=shift,bits=64,operation='rem',mask='linear',valid_count=block,other='tensor')
            ty=f'tensor<{block}xi64>';bt=f'tensor<{block}xi1>';source=c.mlir()
            added=f'%huge = arith.constant dense<{divisor}> : {ty}\n%large_rem = arith.remsi %x, %huge : {ty}\n%cancel = arith.subi %large_rem, %x : {ty}\n%bias = arith.addi %cancel, %huge : {ty}\n%safe = arith.addi %bias, %rem : {ty}\n%valid = arith.cmpi sge, %x, %huge : {ty}\n'
            source=source.replace('%ps = tt.splat',added+'%ps = tt.splat').replace('%ps, %rem :','%ps, %safe :').replace('%ptr, %mlinear, %other','%ptr, %valid, %other')
            actual,addresses=t.numerical_eval(run(a.opt,source),c)
            x=np.arange(block,dtype=object)+shift;valid=x>=divisor
            indices=t.wrap_integer(x%divisor-x+divisor+x%3,64)
            expected=-17+np.arange(block)*.25;expected[valid]=t.MEMORY[indices[valid]]
            np.testing.assert_array_equal(actual,expected)
            assert set(map(int,addresses))<=set(map(int,indices[valid]))
            count+=1
        return dict(cases=count)
    test('i64_period_budget_overflow',huge_periods)
    def fallback():
        rng=random.Random(52);_,ir,_,_=t.clamp_case(rng,0)
        cases={}
        # Volatility is tested through an explicit attribute on the load.
        cases['volatile']=re.sub(r'(tt.load [^\n]+?)( : tensor<)',r'\1 {isVolatile = true}\2',ir)
        cases['runtime_divisor']=re.sub(r'%d = arith.constant dense<\d+> : (tensor<[^>]+>)',r'%d = tt.splat %length : i'+str(32 if 'i32' in ir.splitlines()[0] else 64)+r' -> \1',ir)
        cases['negative_divisor']=re.sub(r'(%d = arith.constant dense<)\d+',r'\g<1>-7',ir)
        checks=[]
        for name,source in cases.items():
            off=run(a.opt,source,False);on=run(a.opt,source)
            if off!=on:raise AssertionError('not an unchanged fallback: '+name)
            checks.append(name)
        return checks
    test('unsafe_domains_preserved',fallback)
    def filecheck():
        unit=Path(a.source)/'third_party/ascend/unittest/Conversion/General/TritonToStructured';count=0
        for file in sorted(unit.glob('*.mlir')):
          pending=''
          for line in file.read_text().splitlines():
            if not line.startswith('// RUN:'):continue
            command=pending+line[7:].strip()
            if command.endswith(chr(92)):pending=command[:-1]+' ';continue
            pending='';data=None
            for stage in command.replace('%s',str(file)).split('|'):
                argv=shlex.split(stage)
                if argv[0]=='triton-opt':argv[0]=a.opt
                p=subprocess.run(argv,input=data,capture_output=True)
                if p.returncode:raise AssertionError(file.name+'\n'+p.stderr.decode()[-3000:])
                data=p.stdout
            count+=1
        return dict(commands=count)
    test('existing_filecheck',filecheck)
    return int(any(not r['ok'] for r in rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--baseline',required=True);p.add_argument('--source',required=True);p.add_argument('--out',required=True);p.add_argument('--only');sys.exit(main(p.parse_args()))
