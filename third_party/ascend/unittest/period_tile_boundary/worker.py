"""Time exact masked boundary kernels against the frozen old Off/On compiler."""
from pathlib import Path
import hashlib,json,os,statistics,sys,time,traceback
r=Path(__file__).resolve().parent;plan=json.loads((r/'plan.json').read_text())
index=int(sys.argv[1]);variant=sys.argv[2];case=plan['cases'][index];cfg=plan['variants'][variant]
out=r/variant/str(index);out.mkdir(parents=True,exist_ok=False)
for key,name in [('TRITON_CACHE_DIR','cache/triton'),('TMPDIR','tmp'),('XDG_CACHE_HOME','cache/xdg'),
                 ('TRITON_HOME','home'),('ASCEND_CACHE_PATH','cache/ascend'),('ASCEND_WORK_PATH','cache/work'),('ASCEND_PROCESS_LOG_PATH','logs')]:
 p=out/name;p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
sys.path.insert(0,cfg['source']+'/python')
record=dict(index=index,case=case,variant=variant,platform=plan['host'],native_sha256=cfg['native_sha256'],
            warmup=3,samples=3,rounds=1,launches_per_sample=20,
            kernel_source_sha256=hashlib.sha256((r/'boundary_kernels.py').read_bytes()).hexdigest())
try:
 import numpy as np
 import torch,torch_npu,triton
 import triton._C.libtriton as native
 assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()==cfg['native_sha256']
 from boundary_kernels import rectangles
 torch.set_num_threads(2);torch.npu.set_device(0)
 rows,tile=case['rows'],case['tile'];n=rows*tile
 dtype=np.float16 if case['dtype']=='float16' else np.float32
 inp=((np.arange(128*256,dtype=np.float32)%997)/8).astype(dtype)
 x=torch.from_numpy(inp).to('npu');y=torch.full((n+64,),-12345.,device='npu',dtype=torch.float32)
 rr=np.arange(rows)[:,None];cc=np.arange(tile)[None,:]
 xx=rr*case['D']+case['S']+cc*case['K'];rem=xx%case['D'];addr=rr*256+rem
 mask=(rr<rows-1)&(cc<tile-1)&(rem<case['cap'])
 other=7. if case['other']==0 else np.nan if case['other']==1 else -(rr*tile+cc)-17.
 other=np.asarray(other,dtype=dtype).astype(np.float32)
 reference=np.full(n+64,-12345.,dtype=np.float32)
 reference[:n]=np.where(mask,inp[addr].astype(np.float32),other).ravel()
 kwargs=dict(D=case['D'],S=case['S'],K=case['K'],ROWS=rows,T=tile,KIND=1,
             VALID_R=rows-1,LOW_C=0,VALID_C=tile-1,MASK_CAP=case['cap'],OTHER=case['other'],BITS=case['bits'],STORE=False)
 options=dict(optimize_dynamic_offset=variant!='old_off',compile_mode='unstructured_in_simt' if plan['host']=='a5' else 'simd')
 start=time.monotonic();kernel=rectangles.warmup(x,y,grid=(1,),**kwargs,**options)
 record['compile_s']=time.monotonic()-start
 for stage in ['ttir','ttadapter']:
  text=kernel.asm[stage];(out/(stage+'.mlir')).write_text(text);record[stage+'_sha256']=hashlib.sha256(text.encode()).hexdigest()
 rectangles[(1,)](x,y,**kwargs,**options);torch.npu.synchronize()
 actual=y.cpu().numpy();equal=(actual==reference)|(np.isnan(actual)&np.isnan(reference))
 record.update(numeric_ok=bool(equal.all()),bad_lanes=int((~equal).sum()),guard_ok=bool(equal[n:].all()),
               input_sha256=hashlib.sha256(inp.tobytes()).hexdigest(),output_sha256=hashlib.sha256(actual.tobytes()).hexdigest())
 np.save(out/'output.npy',actual)
 if variant!='old_off':
  prior=np.load(r/'old_off'/str(index)/'output.npy')
  record['exact_vs_old_off']=bool(np.array_equal(prior,actual,equal_nan=True))
 if not record['numeric_ok']:raise ValueError('Output differs from independent reference')
 graph=torch.npu.NPUGraph()
 with torch.npu.graph(graph):
  for _ in range(20):rectangles[(1,)](x,y,**kwargs,**options)
 torch.npu.synchronize();y.fill_(-12345.)
 for _ in range(3):graph.replay()
 torch.npu.synchronize()
 assert np.array_equal(y.cpu().numpy(),actual,equal_nan=True)
 samples=[]
 for _ in range(3):
  a=torch.npu.Event(enable_timing=True);b=torch.npu.Event(enable_timing=True)
  a.record();graph.replay();b.record();b.synchronize();samples.append(a.elapsed_time(b)*1000/20)
 record.update(status='ok',latency_samples_us=samples,latency_median_us=statistics.median(samples),timing_method='npu_graph_replay_20_kernels')
except Exception:record.update(status='failed',error=traceback.format_exc())
(out/'result.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
if record['status']!='ok':raise SystemExit(1)
