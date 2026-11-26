"""Compile-only gates and valid-allocation device checks for masked scalar reads."""
import argparse,hashlib,json,os,sys,traceback
from pathlib import Path
import torch,torch_npu,triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
import triton._C.libtriton as native

@triton.jit
def uniform(P,O,LOW,HIGH,ACTIVE,B:tl.constexpr,NAN:tl.constexpr,MODE:tl.constexpr,VOLATILE:tl.constexpr):
    lane=tl.arange(0,B)
    ptr=P+tl.full((B,),0,tl.int32)
    if MODE==0: mask=(lane>=LOW)&(lane<HIGH)
    elif MODE==1: mask=tl.full((B,),False,tl.int1)
    elif MODE==2: mask=tl.full((B,),True,tl.int1)
    elif MODE==3: mask=tl.full((B,),ACTIVE,tl.int1)
    else: mask=(lane%3)==1
    other=tl.full((B,),float('nan'),tl.float32) if NAN else -17.+lane.to(tl.float32)*.25
    value=tl.load(ptr,mask,other,cache_modifier='.ca',eviction_policy='evict_first',volatile=VOLATILE)
    tl.store(O+lane,value)

@triton.jit
def uniform2(P,O,LOW,HIGH,YLOW,YHIGH,BX:tl.constexpr,BY:tl.constexpr):
    x=tl.arange(0,BX)[:,None];y=tl.arange(0,BY)[None,:]
    ptr=P+tl.full((BX,BY),0,tl.int32)
    mask=(x>=LOW)&(x<HIGH)&(y>=YLOW)&(y<YHIGH)
    value=tl.load(ptr,mask,other=-17.+x.to(tl.float32)*.25+y.to(tl.float32)*.5)
    tl.store(O+x*BY+y,value)

@triton.jit
def scalar(P,O,ACTIVE,NAN:tl.constexpr,OTHER:tl.constexpr):
    if OTHER: value=tl.load(P,ACTIVE,other=float('nan') if NAN else 31.)
    else: value=tl.load(P,ACTIVE)
    tl.store(O,value)

@triton.jit
def scalar_volatile(P,O,ACTIVE):
    value=tl.load(P,ACTIVE,other=31.,volatile=True)
    tl.store(O,value)

def guarded_reads(adapter):
    # All top-level scalar memory reads are indented four spaces in this IR.
    # A recognized masked scalar/constant-address load must be nested in a
    # guard. Arbitrary/volatile vector masks keep indirect masked accesses.
    return [line for line in adapter.splitlines() if 'memref.load ' in line and len(line)-len(line.lstrip())<=4]

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    target=GPUTarget('npu','Ascend950PR_9579',0);rows=[]
    if a.device:
        from composite_test_resources import wait_exclusive
        wait_exclusive('scalar-mask-safety',out)
        torch.npu.set_device(0);torch.set_num_threads(1)
    plans=[]
    for block in [32,128,256]:
      for nan in [False,True]:
        plans.append(('uniform',uniform,dict(P='*fp32',O='*fp32',LOW='i32',HIGH='i32',ACTIVE='i1'),dict(B=block,NAN=nan,MODE=0,VOLATILE=False)))
    for mode in [1,2,3,4]:
        plans.append(('uniform',uniform,dict(P='*fp32',O='*fp32',LOW='i32',HIGH='i32',ACTIVE='i1'),dict(B=128,NAN=False,MODE=mode,VOLATILE=False)))
    plans.append(('uniform',uniform,dict(P='*fp32',O='*fp32',LOW='i32',HIGH='i32',ACTIVE='i1'),dict(B=128,NAN=False,MODE=0,VOLATILE=True)))
    plans.append(('uniform2',uniform2,dict(P='*fp32',O='*fp32',LOW='i32',HIGH='i32',YLOW='i32',YHIGH='i32'),dict(BX=32,BY=8)))
    for nan,other in [(False,True),(True,True),(False,False)]:
        plans.append(('scalar',scalar,dict(P='*fp32',O='*fp32',ACTIVE='i1'),dict(NAN=nan,OTHER=other)))
    plans.append(('scalar_volatile',scalar_volatile,dict(P='*fp32',O='*fp32',ACTIVE='i1'),dict()))
    for enabled in [False,True]:
      for num,(kind,fn,signature,constants) in enumerate(plans):
        row=dict(kind=kind,constants=constants,enabled=enabled)
        try:
          opts=dict(optimize_dynamic_offset=True,enable_composite_index_linearization=enabled,enable_mask_fallback_conversion=False)
          compiled=triton.compile(triton.compiler.ASTSource(fn,signature=signature,constexprs=constants),target=target,options=opts)
          assert kind!='scalar_volatile','volatile scalar unexpectedly compiled; verify real backend volatile support'
          adapter=compiled.asm['ttadapter'];path=out/f'{num}-{enabled}.ttadapter';path.write_text(adapter)
          row['adapter']=str(path)
          if kind!='uniform' or constants['MODE'] not in [1,2]:
            assert not guarded_reads(adapter), 'unguarded scalar read: '+str(guarded_reads(adapter))
          if constants.get('VOLATILE'):
            assert 'isVolatile = true' in adapter,'volatile access lost'
          if a.device:
            p=torch.tensor([2.25],device='npu');checks=0
            n=constants.get('B',constants.get('BX',1)*constants.get('BY',1))
            for low,high in [(13,13),(17,9),(0,n),(1,2),(3,min(27,n)),(-9,-1),(n+1,n+9)]:
              output=torch.full((n+32,),-1234.,device='npu')
              if kind=='uniform':
                i=torch.arange(n);active=low!=high;mode=constants['MODE']
                mask=(i>=low)&(i<high) if mode==0 else torch.full((n,),mode==2 or (mode==3 and active)) if mode in [1,2,3] else i%3==1
                other=torch.full((n,),float('nan')) if constants['NAN'] else -17.+i.float()*.25
                expected=torch.where(mask,2.25,other)
                fn[(1,)](p,output,low,high,active,**constants,**opts)
              elif kind=='uniform2':
                x=torch.arange(constants['BX'])[:,None];y=torch.arange(constants['BY'])[None,:]
                mask=(x>=low)&(x<high)&(y>=2)&(y<7)
                expected=torch.where(mask,2.25,-17.+x.float()*.25+y.float()*.5).flatten()
                fn[(1,)](p,output,low,high,2,7,**constants,**opts)
              else:
                active=low!=high
                fn[(1,)](p,output,active,**constants,**opts)
                expected=torch.tensor([2.25 if active else float('nan') if constants['NAN'] else 31.])
              torch.npu.synchronize();actual=output.cpu()
              if kind!='scalar' or constants['OTHER'] or active:
                torch.testing.assert_close(actual[:n],expected,rtol=0,atol=0,equal_nan=True)
              assert bool((actual[n:]==-1234.).all()),'output guard modified'
              checks+=1
            row['device_checks']=checks
          row['ok']=True
        except Exception as exc:
          error=traceback.format_exc()
          if kind=='scalar_volatile' and isinstance(exc,triton.compiler.errors.MLIRCompilationError):
            row.update(ok=True,expected_unsupported=True,error=error)
          else:
            row.update(ok=False,error=error)
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=rows),indent=2))
        if not row['ok']:return 1
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--device',action='store_true');sys.exit(main(p.parse_args()))
