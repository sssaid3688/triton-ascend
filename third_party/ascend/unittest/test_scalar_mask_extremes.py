"""Dynamic signed bounds, negative/static origins, and scalar-mask fallbacks."""
import argparse,hashlib,json,random,sys,traceback
from pathlib import Path
import torch,torch_npu,triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
import triton._C.libtriton as native
from test_scalar_mask_safety import guarded_reads

@triton.jit
def kernel(P,O,LOW,HIGH,SHIFT:tl.constexpr,B:tl.constexpr,I64:tl.constexpr):
    lane=tl.arange(0,B)
    x=lane.to(tl.int64) if I64 else lane
    x=x+SHIFT
    ptr=P+tl.full((B,),0,tl.int32)
    value=tl.load(ptr,(x>=LOW)&(x<HIGH),other=-17.+lane.to(tl.float32)*.25)
    tl.store(O+lane,value)

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    if a.device:
        from composite_test_resources import wait_exclusive
        wait_exclusive('scalar-mask-extremes',out)
        torch.npu.set_device(0);torch.set_num_threads(1)
    rng=random.Random(594)
    for bits in [32,64]:
      lowlim=-(1<<(bits-1));highlim=(1<<(bits-1))-1
      for block in [32,128]:
       for shift in [lowlim,-100,0,100,highlim-block+1]:
        for enabled in [False,True]:
          row=dict(bits=bits,block=block,shift=shift,enabled=enabled)
          try:
            meta=dict(SHIFT=shift,B=block,I64=bits==64)
            opts=dict(optimize_dynamic_offset=True,enable_composite_index_linearization=enabled,enable_mask_fallback_conversion=False)
            source=triton.compiler.ASTSource(kernel,signature=dict(P='*fp32',O='*fp32',LOW='i'+str(bits),HIGH='i'+str(bits)),constexprs=meta)
            compiled=triton.compile(source,target=GPUTarget('npu','Ascend950PR_9579',0),options=opts)
            adapter=compiled.asm['ttadapter'];path=out/f'{len(rows)}.ttadapter';path.write_text(adapter)
            assert not guarded_reads(adapter),'unprotected scalar read'
            row.update(adapter=str(path),indirect='triton_indirect_load' in adapter)
            if a.device:
              bounds=[(lowlim,highlim),(lowlim,lowlim),(highlim,highlim),(highlim,lowlim),(shift,shift+1),
                      (max(lowlim,shift-1),min(highlim,shift+block)),(lowlim,min(highlim,shift)),
                      (max(lowlim,shift+block-1),highlim)]
              for _ in range(8):
                bounds.append((rng.randint(lowlim,highlim),rng.randint(lowlim,highlim)))
              p=torch.tensor([2.25],device='npu');x=torch.arange(block,dtype=torch.int64)+shift
              for lower,upper in bounds:
                result=torch.full((block+32,),-1234.,device='npu')
                kernel[(1,)](p,result,lower,upper,**meta,**opts)
                torch.npu.synchronize()
                expected=torch.where((x>=lower)&(x<upper),2.25,-17.+torch.arange(block).float()*.25)
                actual=result.cpu();torch.testing.assert_close(actual[:block],expected,rtol=0,atol=0)
                assert bool((actual[block:]==-1234.).all())
              row['device_checks']=len(bounds)
            row['ok']=True
          except Exception:row.update(ok=False,error=traceback.format_exc())
          rows.append(row);print(json.dumps(row),flush=True)
          (out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=rows),indent=2))
          if not row['ok']:return 1
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--device',action='store_true');sys.exit(main(p.parse_args()))
