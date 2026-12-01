"""Active single-column heads: four periods, three strides, FP16/FP32 and all fallback forms."""
import os,sys,json,time,hashlib,traceback,re
from pathlib import Path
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
source=cfg['sources'][arm];sys.path.insert(0,source+'/python')
import numpy as np
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native
assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()==cfg['hashes'][arm]
torch.set_num_threads(2);torch.npu.set_device(0)

@triton.jit
def rectangles(X,Y,D:tl.constexpr,S:tl.constexpr,K:tl.constexpr,ROWS:tl.constexpr,T:tl.constexpr,
               KIND:tl.constexpr,VALID_R:tl.constexpr,LOW_C:tl.constexpr,VALID_C:tl.constexpr,
               MASK_CAP:tl.constexpr,OTHER:tl.constexpr,BITS:tl.constexpr,STORE:tl.constexpr):
 r=tl.arange(0,ROWS)[:,None]
 c=tl.arange(0,T)[None,:]
 if BITS==64:
  r=r.to(tl.int64);c=c.to(tl.int64)
 x=r*D+S+c*K
 q=x//D
 rem=x%D
 if KIND==0: addr=q*256+c
 else: addr=r*256+rem
 mask=(r<VALID_R)&(c>=LOW_C)&(c<VALID_C)&(rem<MASK_CAP)
 if STORE:
  value=(r*T+c).to(tl.float32)+3
  tl.store(Y+addr,value,mask)
 else:
  if OTHER==0: other=7.
  elif OTHER==1: other=float('nan')
  else: other=(r*T+c).to(tl.float32)*-1.-17.
  value=tl.load(X+addr,mask,other=other)
  tl.store(Y+r*T+c,value)

@triton.jit
def loop_tiles(X,Y,ROWS:tl.constexpr,T:tl.constexpr,KIND:tl.constexpr):
 r=tl.arange(0,ROWS)[:,None]
 c=tl.arange(0,T)[None,:]
 acc=tl.full((ROWS,T),0,tl.float32)
 for start in range(0,128,32):
  x=r*128+start+c
  if KIND==0: addr=(x//128)*256+c
  else: addr=r*256+x%128
  acc+=tl.load(X+addr)
 tl.store(Y+r*T+c,acc)

cases=[{'kind': 1, 'D': 31, 'S': 30, 'K': 2, 'rows': 8, 'tile': 8, 'dtype': 'float32', 'other': 0, 'bits': 32, 'validR': 7, 'lowC': 0, 'validC': 7, 'cap': 31, 'store': False}, {'kind': 1, 'D': 31, 'S': 30, 'K': 3, 'rows': 16, 'tile': 16, 'dtype': 'float32', 'other': 1, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 15, 'cap': 31, 'store': False}, {'kind': 1, 'D': 31, 'S': 30, 'K': 5, 'rows': 32, 'tile': 32, 'dtype': 'float32', 'other': 2, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 31, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 2, 'rows': 8, 'tile': 16, 'dtype': 'float32', 'other': 0, 'bits': 64, 'validR': 7, 'lowC': 0, 'validC': 15, 'cap': 65, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 3, 'rows': 16, 'tile': 32, 'dtype': 'float32', 'other': 1, 'bits': 32, 'validR': 15, 'lowC': 0, 'validC': 31, 'cap': 65, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 5, 'rows': 32, 'tile': 64, 'dtype': 'float32', 'other': 2, 'bits': 64, 'validR': 31, 'lowC': 0, 'validC': 63, 'cap': 65, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 2, 'rows': 32, 'tile': 32, 'dtype': 'float32', 'other': 0, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 127, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 3, 'rows': 16, 'tile': 8, 'dtype': 'float32', 'other': 1, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 7, 'cap': 127, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 5, 'rows': 8, 'tile': 16, 'dtype': 'float32', 'other': 2, 'bits': 32, 'validR': 7, 'lowC': 0, 'validC': 15, 'cap': 127, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 2, 'rows': 16, 'tile': 64, 'dtype': 'float32', 'other': 0, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 63, 'cap': 129, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 3, 'rows': 32, 'tile': 32, 'dtype': 'float32', 'other': 1, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 129, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 5, 'rows': 8, 'tile': 8, 'dtype': 'float32', 'other': 2, 'bits': 64, 'validR': 7, 'lowC': 0, 'validC': 7, 'cap': 129, 'store': False}, {'kind': 1, 'D': 31, 'S': 30, 'K': 2, 'rows': 8, 'tile': 8, 'dtype': 'float16', 'other': 0, 'bits': 32, 'validR': 7, 'lowC': 0, 'validC': 7, 'cap': 31, 'store': False}, {'kind': 1, 'D': 31, 'S': 30, 'K': 3, 'rows': 16, 'tile': 16, 'dtype': 'float16', 'other': 1, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 15, 'cap': 31, 'store': False}, {'kind': 1, 'D': 31, 'S': 30, 'K': 5, 'rows': 32, 'tile': 32, 'dtype': 'float16', 'other': 2, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 31, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 2, 'rows': 8, 'tile': 16, 'dtype': 'float16', 'other': 0, 'bits': 64, 'validR': 7, 'lowC': 0, 'validC': 15, 'cap': 65, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 3, 'rows': 16, 'tile': 32, 'dtype': 'float16', 'other': 1, 'bits': 32, 'validR': 15, 'lowC': 0, 'validC': 31, 'cap': 65, 'store': False}, {'kind': 1, 'D': 65, 'S': 64, 'K': 5, 'rows': 32, 'tile': 64, 'dtype': 'float16', 'other': 2, 'bits': 64, 'validR': 31, 'lowC': 0, 'validC': 63, 'cap': 65, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 2, 'rows': 32, 'tile': 32, 'dtype': 'float16', 'other': 0, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 127, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 3, 'rows': 16, 'tile': 8, 'dtype': 'float16', 'other': 1, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 7, 'cap': 127, 'store': False}, {'kind': 1, 'D': 127, 'S': 126, 'K': 5, 'rows': 8, 'tile': 16, 'dtype': 'float16', 'other': 2, 'bits': 32, 'validR': 7, 'lowC': 0, 'validC': 15, 'cap': 127, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 2, 'rows': 16, 'tile': 64, 'dtype': 'float16', 'other': 0, 'bits': 64, 'validR': 15, 'lowC': 0, 'validC': 63, 'cap': 129, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 3, 'rows': 32, 'tile': 32, 'dtype': 'float16', 'other': 1, 'bits': 32, 'validR': 31, 'lowC': 0, 'validC': 31, 'cap': 129, 'store': False}, {'kind': 1, 'D': 129, 'S': 128, 'K': 5, 'rows': 8, 'tile': 8, 'dtype': 'float16', 'other': 2, 'bits': 64, 'validR': 7, 'lowC': 0, 'validC': 7, 'cap': 129, 'store': False}]
results=[];out=R/arm;out.mkdir(exist_ok=True)
for index,case in enumerate(cases):
 rec=dict(case=case,index=index,arm=arm,native_sha256=cfg['hashes'][arm])
 try:
  rows=case['rows'];tile=case['tile'];size=128*256
  inp=np.arange(size,dtype=np.float32)/8
  half=case['dtype']=='float16'
  if half:inp=inp.astype(np.float16).astype(np.float32)
  x=torch.from_numpy(inp).to(torch.float16 if half else torch.float32).to('npu');y=torch.full((size+64,),-12345.,dtype=torch.float32,device='npu')
  rr=np.arange(rows)[:,None];cc=np.arange(tile)[None,:]
  options=dict(optimize_dynamic_offset=arm=='on',compile_mode='unstructured_in_simt' if cfg['host']=='a5' else 'simd')
  if case.get('loop'):
   fn=loop_tiles;kwargs=dict(ROWS=rows,T=tile,KIND=case['kind'])
   value=np.zeros((rows,tile),dtype=np.float32)
   for start in range(0,128,32):
    xx=rr*128+start+cc
    addr=(xx//128)*256+cc if case['kind']==0 else rr*256+xx%128
    value+=inp[addr]
   ref=np.full(size+64,-12345.,dtype=np.float32);ref[:rows*tile]=value.ravel()
  else:
   fn=rectangles;kwargs=dict(D=case['D'],S=case['S'],K=case['K'],ROWS=rows,T=tile,KIND=case['kind'],
    VALID_R=case['validR'],LOW_C=case['lowC'],VALID_C=case['validC'],MASK_CAP=case['cap'],OTHER=case['other'],BITS=case['bits'],STORE=case['store'])
   xx=rr*case['D']+case['S']+cc*case['K'];rem=xx%case['D']
   addr=(xx//case['D'])*256+cc if case['kind']==0 else rr*256+rem
   mask=(rr<case['validR'])&(cc>=case['lowC'])&(cc<case['validC'])&(rem<case['cap'])
   ref=np.full(size+64,-12345.,dtype=np.float32)
   if case['store']:
    assert len(np.unique(addr))==rows*tile
    ref[addr[mask]]=(rr*tile+cc+3).astype(np.float32)[mask]
   else:
    other=7. if case['other']==0 else np.nan if case['other']==1 else -(rr*tile+cc)-17.
    if half:other=np.asarray(other,dtype=np.float16).astype(np.float32)
    ref[:rows*tile]=np.where(mask,inp[addr],other).ravel()
  began=time.monotonic();kernel=fn.warmup(x,y,grid=(1,),**kwargs,**options)
  rec['compile_s']=time.monotonic()-began
  folder=out/f'{index:03d}';folder.mkdir(exist_ok=True)
  for key in ['ttir','ttadapter']:
   text=kernel.asm.get(key,'');(folder/(key+'.mlir')).write_text(text)
   rec[key+'_sha256']=hashlib.sha256(text.encode()).hexdigest()
  adapter=kernel.asm.get('ttadapter','')
  rec['scalar_loads']=len(re.findall(r'\bmemref.load\b',adapter));rec['scalar_stores']=len(re.findall(r'\bmemref.store\b',adapter))
  rec['adapter_copies']=adapter.count('memref.copy')
  fn[(1,)](x,y,**kwargs,**options);torch.npu.synchronize()
  actual=y.cpu().numpy();bad=~((actual==ref)|(np.isnan(actual)&np.isnan(ref)))
  rec.update(status='ok' if not bad.any() else 'numeric_error',bad_lanes=int(bad.sum()),guard_ok=bool((actual[size:]==ref[size:]).all()))
  if bad.any():
   ids=np.flatnonzero(bad)[:8];rec['first_bad']=ids.tolist();rec['got']=actual[ids].tolist();rec['want']=ref[ids].tolist()
 except Exception:rec.update(status='failed',error=traceback.format_exc())
 results.append(rec);(out/'results.json').write_text(json.dumps(results,indent=2))
 print(json.dumps(rec),flush=True)
 if rec['status']=='failed' and ('507035' in rec['error'] or 'vector core execution' in rec['error']):
  # Later cases in this faulted process cannot provide independent evidence.
  # Keep their status absent and restart them in a fresh process after repair.
  break
if len(results)!=len(cases) or any(row['status']!='ok' for row in results):
 raise SystemExit(1)

if any(row["status"]!="ok" for row in results):raise SystemExit(1)
