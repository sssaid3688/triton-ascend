"""Inactive compressed scalar addresses must never be dereferenced."""
from pathlib import Path
import argparse,hashlib,json,sys,traceback
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native
from triton.backends.compiler import GPUTarget
from composite_test_resources import wait_exclusive

@triton.jit
def kernel(P,O,LOW,HIGH,KIND:tl.constexpr,D:tl.constexpr,U:tl.constexpr,B:tl.constexpr):
    lane=tl.arange(0,B)
    if KIND==0:
        x=tl.program_id(0)*B+lane
        address=tl.minimum(tl.maximum(x//D,0),U)
    else:
        x=lane
        address=tl.maximum(x,U)
    value=tl.load(P+address,(x>=LOW)&(x<HIGH),other=-17.+lane.to(tl.float32)*.25)
    tl.store(O+lane,value)

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if not a.compile_only:
        wait_exclusive('inactive_scalar_addresses',out)
        torch.npu.set_device(0);torch.set_num_threads(1)
    rows=[]
    for kind in [0,1]:
      for d in [3,7,65,129]:
        row=dict(kind=kind,divisor=d)
        try:
          constants=dict(KIND=kind,D=d,U=1<<25,B=128)
          k=triton.compile(triton.compiler.ASTSource(kernel,
              signature=dict(P='*fp32',O='*fp32',LOW='i32',HIGH='i32'),
              constexprs=constants),target=GPUTarget('npu','Ascend950PR_9579',0),
              options=dict(optimize_dynamic_offset=True,enable_composite_index_linearization=True,
                           enable_mask_fallback_conversion=False))
          path=out/f'kind{kind}-d{d}.ttadapter';path.write_text(k.asm['ttadapter'])
          row.update(adapter=str(path),adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     device_numerical='not_run')
          # The only allocation is one element. A read of the unused clamp
          # boundary would be out of bounds; the runtime mask is wholly false.
          if not a.compile_only:
            p=torch.ones((1,),device='npu');o=torch.full((160,),-1234.,device='npu')
            k[(1,1,1)](p,o,13,13)
            torch.npu.synchronize();actual=o.cpu()
            torch.testing.assert_close(actual[:128],-17.+torch.arange(128).float()*.25,rtol=0,atol=0)
            assert bool((actual[128:]==-1234).all())
            row['device_numerical']='passed'
          row.update(ok=True)
        except Exception:row.update(ok=False,error=traceback.format_exc())
        rows.append(row);print(json.dumps(row),flush=True)
        (out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=rows),indent=2))
        if not row['ok']:return 1
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--compile-only',action='store_true')
    sys.exit(main(p.parse_args()))
