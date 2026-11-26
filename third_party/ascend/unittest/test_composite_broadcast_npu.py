"""General quotient/clamp assembly correctness, with reproducible parameters.

Periods, block sizes, phases, intervals and output types vary independently.
Every output lane (including masked other) and the output guard is checked.
"""
from pathlib import Path
import argparse,hashlib,json,random,sys,traceback
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native
from composite_test_resources import wait_exclusive

@triton.jit
def kernel(P,O,LOW,HIGH,D:tl.constexpr,SHIFT:tl.constexpr,B:tl.constexpr,U:tl.constexpr,NAN:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=i+SHIFT
    address=tl.minimum(tl.maximum(x//D,0),U)
    other=tl.full((B,),float('nan'),tl.float32) if NAN else -17.+i.to(tl.float32)*.25
    v=tl.load(P+address,(x>=LOW)&(x<HIGH),other)
    tl.store(O+i,v)

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    wait_exclusive('general_broadcast_assembly',out)
    torch.npu.set_device(0);torch.set_num_threads(1);rng=random.Random(594)
    cases=[]
    for d in [3,5,7,16,30,63,65,127,129,257]:
      for b in [128,1024]:
        for phase in [0,1,d-1]:
          n=b*2;lo=rng.choice([phase,phase+1,phase+b//3]);hi=rng.choice([lo,lo+1,phase+n-1,phase+n])
          cases.append(dict(d=d,b=b,phase=phase,lo=lo,hi=hi,n=n,u=(n+phase)//d+1,nan=len(cases)%7==0,dtype=['float32','bfloat16'][len(cases)%2]))
    records=[]
    for c in cases:
      row=dict(case=c)
      try:
        dtype=getattr(torch,c['dtype']);i=torch.arange(c['n'],dtype=torch.int64);x=i+c['phase']
        src=(torch.arange(c['u']+1).float()*3.25).to(dtype);p=src.npu()
        o=torch.full((c['n']+32,),-1234.,device='npu',dtype=dtype)
        other=torch.full((c['n'],),float('nan')) if c['nan'] else -17.+i.float()*.25
        expected=torch.where((x>=c['lo'])&(x<c['hi']),src[(x//c['d']).clamp(0,c['u'])].float(),other).to(dtype)
        k=kernel[(2,)](p,o,c['lo'],c['hi'],D=c['d'],SHIFT=c['phase'],B=c['b'],U=c['u'],NAN=c['nan'],optimize_dynamic_offset=True,enable_composite_index_linearization=True,enable_mask_fallback_conversion=False)
        torch.npu.synchronize();actual=o.cpu()
        torch.testing.assert_close(actual[:c['n']],expected,rtol=0,atol=0,equal_nan=True)
        assert bool((actual[c['n']:]==-1234).all())
        adapter=k.asm.get('ttadapter','')
        row.update(ok=True,structured=bool('memref.copy' in adapter),buffer_broadcast='linalg.broadcast ins(' in adapter and 'memref.reinterpret_cast' in adapter)
        folder=out/f'case-{len(records):03}';folder.mkdir(exist_ok=True)
        for stage in ['ttir','ttadapter','bcmlir']:
          if isinstance(k.asm.get(stage),str):(folder/(stage+'.mlir')).write_text(k.asm[stage])
      except Exception:row.update(ok=False,error=traceback.format_exc())
      records.append(row);print(json.dumps(row),flush=True)
      (out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=records),indent=2))
      if not row['ok']:break
    return int(any(not r['ok'] for r in records))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);sys.exit(main(p.parse_args()))
