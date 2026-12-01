"""Exact NumPy reference for independent periods, transposes and retained axes."""
from pathlib import Path
import hashlib,json,os,re,sys,time,traceback
# These explicit device suites must not initialize an NPU during pytest collection.
if __name__ != '__main__':
 import pytest
 pytest.skip('Run this device suite explicitly with --source and --platform',allow_module_level=True)
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,required=True,help='Built compiler checkout')
parser.add_argument('--out',type=Path,required=True,help='New result directory')
parser.add_argument('--platform',choices=['a2','a3','a5'],required=True)
parser.add_argument('--arm',choices=['off','on'],default='on')
args=parser.parse_args();R=args.out.resolve();R.mkdir(parents=True,exist_ok=False)
arm=args.arm;source=str(args.source.resolve())
cfg=dict(host=args.platform,sources={arm:source},hashes={arm:hashlib.sha256((args.source/'python/triton/_C/libtriton.so').read_bytes()).hexdigest()})
for key,name in [('TRITON_CACHE_DIR','triton'),('TMPDIR','tmp'),('XDG_CACHE_HOME','xdg'),('ASCEND_CACHE_PATH','ascend'),('ASCEND_WORK_PATH','ascend-work'),('ASCEND_PROCESS_LOG_PATH','logs'),('TRITON_HOME','triton-home')]:
 path=R/'cache'/name;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
os.environ['PYTHONDONTWRITEBYTECODE']='1'
root=R
sys.path.insert(0,cfg['sources'][arm]+'/python')
import numpy as np
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native
assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()==cfg['hashes'][arm]
torch.set_num_threads(2);torch.npu.set_device(0)

@triton.jit
def multiaxis(X,Y,D0:tl.constexpr,D1:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,
              K0:tl.constexpr,K1:tl.constexpr,T0:tl.constexpr,T1:tl.constexpr,
              DEPTH:tl.constexpr,TRANS:tl.constexpr,STORE:tl.constexpr,EMPTY:tl.constexpr):
 if DEPTH==1:
  r=tl.arange(0,T0)[:,None];c=tl.arange(0,T1)[None,:]
  z=0
 else:
  z=tl.arange(0,DEPTH)[:,None,None]
  r=tl.arange(0,T0)[None,:,None];c=tl.arange(0,T1)[None,None,:]
 a=(S0+r*K0)%D0;b=(S1+c*K1)%D1
 addr=z*65536+a*256+b
 lane=z*(T0*T1)+r*T1+c
 mask=(r<T0-1)&(c>=1)&(c<T1-1)&(a<D0-1)&(b<D1-1)
 if EMPTY:mask=mask&(r<0)
 if TRANS:
  if DEPTH==1:
   addr=tl.trans(addr,(1,0));lane=tl.trans(lane,(1,0));mask=tl.trans(mask,(1,0))
  else:
   addr=tl.trans(addr,(2,0,1));lane=tl.trans(lane,(2,0,1));mask=tl.trans(mask,(2,0,1))
 if STORE:
  tl.store(Y+addr,(lane+3).to(Y.dtype.element_ty),mask)
 else:
  other=(-lane-17).to(X.dtype.element_ty)
  value=tl.load(X+addr,mask,other=other)
  tl.store(Y+lane,value)

cases=[]
for dtype in ['float32','float16']:
 for depth,trans in [(1,False),(1,True),(2,False),(2,True)]:
  cases.append(dict(dtype=dtype,depth=depth,trans=trans,D0=30,D1=31,S0=22,S1=23,K0=1,K1=1,T0=16,T1=16,store=False,empty=False))
  cases.append(dict(dtype=dtype,depth=depth,trans=trans,D0=65,D1=30,S0=49,S1=14,K0=2,K1=3,T0=16,T1=16,store=False,empty=False))
 for depth,trans in [(1,False),(2,True)]:
  cases.append(dict(dtype=dtype,depth=depth,trans=trans,D0=30,D1=31,S0=22,S1=23,K0=1,K1=1,T0=16,T1=16,store=True,empty=False))
 cases.append(dict(dtype=dtype,depth=2,trans=True,D0=30,D1=31,S0=22,S1=23,K0=1,K1=1,T0=16,T1=16,store=False,empty=True))
 # Sixteen crossed rectangles exceed the eight-leaf budget: correctness still
 # required, but preserving the original operation is expected and acceptable.
 cases.append(dict(dtype=dtype,depth=1,trans=False,D0=7,D1=7,S0=6,S1=6,K0=1,K1=1,T0=16,T1=16,store=False,empty=False,budget_fallback=True))

out=root/arm;out.mkdir(exist_ok=False);results=[]
for index,case in enumerate(cases):
 if os.environ.get('PERIOD_CASE_INDICES') and index not in [int(i) for i in os.environ['PERIOD_CASE_INDICES'].split(',')]:continue
 row=dict(index=index,case=case,native_sha256=cfg['hashes'][arm])
 try:
  npdtype=np.float32 if case['dtype']=='float32' else np.float16
  size=case['depth']*65536;inp=((np.arange(size,dtype=np.int64)*17)%1009).astype(npdtype)/8
  x=torch.from_numpy(inp).to('npu');y=torch.full((size+64,),-1234,dtype=getattr(torch,case['dtype']),device='npu')
  z=np.arange(case['depth'])[:,None,None];r=np.arange(case['T0'])[None,:,None];c=np.arange(case['T1'])[None,None,:]
  a=(case['S0']+r*case['K0'])%case['D0'];b=(case['S1']+c*case['K1'])%case['D1']
  addr=z*65536+a*256+b;lane=z*(case['T0']*case['T1'])+r*case['T1']+c
  mask=np.broadcast_to((r<case['T0']-1)&(c>=1)&(c<case['T1']-1)&(a<case['D0']-1)&(b<case['D1']-1),addr.shape).copy()
  if case['empty']:mask[:]=False
  expected=np.full(size+64,-1234,dtype=npdtype)
  if case['store']:
   assert len(np.unique(addr[mask]))==mask.sum()
   expected[addr[mask]]=(lane+3).astype(npdtype)[mask]
  else:expected[:lane.size]=np.where(mask,inp[addr],(-lane-17).astype(npdtype)).ravel()
  kwargs={k:case[k] for k in ['D0','D1','S0','S1','K0','K1','T0','T1']}
  kwargs.update(DEPTH=case['depth'],TRANS=case['trans'],STORE=case['store'],EMPTY=case['empty'])
  options=dict(optimize_dynamic_offset=arm=='on',compile_mode='unstructured_in_simt' if cfg['host']=='a5' else 'simd')
  start=time.monotonic();kernel=multiaxis.warmup(x,y,grid=(1,),**kwargs,**options);row['compile_s']=time.monotonic()-start
  dest=out/f'{index:03d}';dest.mkdir()
  for stage in ['ttir','ttadapter']:
   text=kernel.asm.get(stage,'');(dest/(stage+'.mlir')).write_text(text)
   row[stage+'_sha256']=hashlib.sha256(text.encode()).hexdigest()
  text=kernel.asm.get('ttadapter','')
  row['scalar_loads']=len(re.findall(r'\bmemref.load\b',text));row['scalar_stores']=len(re.findall(r'\bmemref.store\b',text));row['adapter_copies']=text.count('memref.copy')
  multiaxis[(1,)](x,y,**kwargs,**options);torch.npu.synchronize()
  actual=y.cpu().numpy();bad=actual!=expected
  row.update(status='ok' if not bad.any() else 'numeric_error',bad_lanes=int(bad.sum()),guard_ok=bool(np.array_equal(actual[size:],expected[size:])))
  if bad.any():
   ids=np.flatnonzero(bad)[:8];row['first_bad']=ids.tolist();row['got']=actual[ids].tolist();row['want']=expected[ids].tolist()
 except Exception:row.update(status='failed',error=traceback.format_exc())
 results.append(row);(out/'results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True)

if any(row["status"]!="ok" for row in results):raise SystemExit(1)
