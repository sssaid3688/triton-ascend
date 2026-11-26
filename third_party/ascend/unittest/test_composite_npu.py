"""A5 device correctness and paired timing for composite address lowering."""
import os,sys,json,time,statistics,traceback,hashlib,argparse
from pathlib import Path
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native

def prepare_timed_batches(launchers, graph_requested, reset, validate, repeats=100):
    """Prepare equal A/B timing modes; verify replay really writes its outputs.

    A fallback measures launch-inclusive event time. Graph mode amortizes one
    replay over 100 cached kernel launches; it is not a cold-cache measurement.
    Numerical/guard assertion failures are fatal, never timing fallbacks.
    """
    def dispatch(enable):
        for _ in range(repeats): launchers[enable]()
    batches={enable:(lambda enable=enable:dispatch(enable)) for enable in launchers}
    info=dict(mode='launch_inclusive_event_batch', graph_requested=graph_requested,
              kernel_launches_per_batch=repeats,
              warning='Includes host dispatch gaps; do not interpret as pure kernel latency.')
    if not graph_requested:return batches,info
    graphs={}
    try:
        capture_stream=torch.npu.Stream()
        # The outer stream context also restores the original stream if the
        # graph context raises during capture_begin/capture_end.
        with torch.npu.stream(capture_stream):
            for enable in launchers:
                graph=torch.npu.NPUGraph();graphs[enable]=graph
                with torch.npu.graph(graph,stream=capture_stream):
                    dispatch(enable)
        for enable,graph in graphs.items():
            reset(enable);torch.npu.synchronize()
            graph.replay();torch.npu.synchronize()
            validate(enable)
        for graph in graphs.values():
            for _ in range(3):graph.replay()
        torch.npu.synchronize()
    except (AttributeError,RuntimeError) as exc:
        info['graph_fallback_reason']=f'{type(exc).__name__}: {exc}'
        # If capture left the runtime unusable, this raises and stops the case.
        # Do not report timings from a broken capture/stream state.
        for graph in graphs.values():graph.reset()
        torch.npu.synchronize()
        for enable in launchers:
            reset(enable);launchers[enable]();torch.npu.synchronize();validate(enable)
        return batches,info
    return {enable:graph.replay for enable,graph in graphs.items()},dict(
        mode='npu_graph_event_batch',graph_requested=True,
        kernel_launches_per_batch=repeats,replay_output_and_guard_verified=True,
        warning='Device elapsed per launch in a warm-cache batch; graph replay overhead is amortized, not separately subtracted.')

@triton.jit
def clamp_kernel(P,O,N,SHIFT,D:tl.constexpr,L:tl.constexpr,U:tl.constexpr,B:tl.constexpr,I64:tl.constexpr=False):
    i=tl.program_id(0)*B+tl.arange(0,B)
    if I64: i=i.to(tl.int64)
    x=i+SHIFT
    address=tl.minimum(tl.maximum(x//D,L),U)
    active=x<SHIFT+N
    value=tl.load(P+address,active,other=-17.0+i.to(tl.float32)*.25)
    tl.store(O+i,value,i<N)

@triton.jit
def radix_kernel(P,O,N,F:tl.constexpr,P0:tl.constexpr,Q:tl.constexpr,B:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B)
    offset=x%F+F*((x//(F*P0))%Q)+F*Q*((x//F)%P0)+F*P0*Q*(x//(F*P0*Q))
    v=tl.load(P+offset,x<N,other=-17.)
    tl.store(O+x,v,x<N)

@triton.jit
def cat_kernel(P,O,NX:tl.constexpr,NY:tl.constexpr,PERIOD:tl.constexpr,PITCH:tl.constexpr,BX:tl.constexpr=32,BY:tl.constexpr=8):
    x=tl.program_id(0)*BX+tl.arange(0,BX)[:,None]
    y=tl.program_id(1)*BY+tl.arange(0,BY)[None,:]
    offset=tl.minimum(tl.maximum(y+PITCH*(x%PERIOD),0),PITCH*PERIOD-1)
    active=(x<NX)&(y<NY)
    v=tl.load(P+offset,active,other=-17.+x.to(tl.float32)*.25)
    tl.store(O+y*NX+x,v,active)

def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    from composite_test_resources import wait_exclusive
    wait_exclusive('composite_microbenchmark',out)
    torch.npu.set_device(0);torch.set_num_threads(1)
    records=[]
    cases=[('clamp',dict(n=371,shift=1,d=7,l=4,u=10,b=128,i64=False)),
           ('clamp',dict(n=127,shift=1,d=30,l=2,u=7,b=128,i64=True)),
           ('clamp',dict(n=0,shift=0,d=5,l=3,u=8,b=128,i64=False)),
           ('clamp',dict(n=16770,shift=0,d=130,l=0,u=128,b=1024,i64=False)),
           ('cat',dict(nx=32,ny=129,period=16,pitch=129)),
           ('cat',dict(nx=17,ny=127,period=16,pitch=129)),
           ('radix',dict(n=4*129*768,f=64,p=12,q=129,b=1024)),
           ('radix',dict(n=4*128*768,f=64,p=12,q=128,b=1024))]
    if args.quick: cases=cases[:1]+cases[4:5]+cases[6:7]
    for kind,case in cases:
      row=dict(kind=kind,case=case,versions={});name=kind+'_'+str(len(records))
      try:
        if kind=='clamp':
          n=case['n'];idx=torch.arange(n,dtype=torch.int64);address=((idx+case['shift'])//case['d']).clamp(case['l'],case['u']);size=case['u']+1
        elif kind=='cat':
          n=case['nx']*case['ny'];x=torch.arange(case['nx'],dtype=torch.int64)[None,:];y=torch.arange(case['ny'],dtype=torch.int64)[:,None];address=(y+case['pitch']*(x%case['period'])).reshape(-1);size=case['pitch']*case['period']
        else:
          n=case['n'];x=torch.arange(n,dtype=torch.int64);f,p,q=case['f'],case['p'],case['q'];address=x%f+f*((x//(f*p))%q)+f*q*((x//f)%p)+f*p*q*(x//(f*p*q));size=n
        source=((torch.arange(size,dtype=torch.int64)*37%10007).float()/16).to(getattr(torch,args.dtype))
        expected=source[address];inp=source.npu();outputs={};launchers={}
        for enable in [False,True]:
          output=torch.full((n+32,),-12345.,device='npu',dtype=getattr(torch,args.dtype));outputs[enable]=output
          meta=dict(optimize_dynamic_offset=True,enable_composite_index_linearization=enable,enable_mask_fallback_conversion=False)
          if kind=='clamp':
            launch=lambda output=output,meta=meta:clamp_kernel[(max(1,triton.cdiv(n,case['b'])),)](inp,output,n,case['shift'],D=case['d'],L=case['l'],U=case['u'],B=case['b'],I64=case['i64'],**meta)
          elif kind=='cat':
            launch=lambda output=output,meta=meta:cat_kernel[(triton.cdiv(case['nx'],32),triton.cdiv(case['ny'],8))](inp,output,NX=case['nx'],NY=case['ny'],PERIOD=case['period'],PITCH=case['pitch'],**meta)
          else:
            launch=lambda output=output,meta=meta:radix_kernel[(triton.cdiv(n,case['b']),)](inp,output,n,F=f,P0=p,Q=q,B=case['b'],**meta)
          launchers[enable]=launch;start=time.perf_counter();kernel=launch();torch.npu.synchronize();elapsed=time.perf_counter()-start
          ir=out/name/str(enable);ir.mkdir(parents=True,exist_ok=True)
          for stage in ['ttir','ttadapter','bcmlir']:
            if stage in kernel.asm and isinstance(kernel.asm[stage],str):(ir/(stage+'.mlir')).write_text(kernel.asm[stage])
          actual=output.cpu();torch.testing.assert_close(actual[:n],expected,rtol=0,atol=0)
          sentinel=torch.tensor(-12345.,dtype=actual.dtype)
          assert bool((actual[n:]==sentinel).all()),'store touched guard region'
          adapter=kernel.asm.get('ttadapter','')
          row['versions'][str(enable)]=dict(ok=True,first_launch_s=elapsed,indirect_load_calls=sum('call @triton_indirect_load' in line for line in adapter.splitlines()),memref_copy=adapter.count('memref.copy'),ir=str(ir))
        if args.benchmark and n:
          for enable in [False,True]:
            for _ in range(10):launchers[enable]()
          torch.npu.synchronize();rounds=[]
          def reset(enable):outputs[enable].fill_(-12345.)
          def validate(enable):
            actual=outputs[enable].cpu()
            torch.testing.assert_close(actual[:n],expected,rtol=0,atol=0)
            sentinel=torch.tensor(-12345.,dtype=actual.dtype)
            assert bool((actual[n:]==sentinel).all()),'store touched guard region after timing/replay'
          batches,row['timing']=prepare_timed_batches(launchers,args.graph,reset,validate)
          for round_index in range(5):
            values={}
            for label,enable in ([('baseline_a',False),('candidate',True),('baseline_b',False)] if round_index%2==0 else [('baseline_b',False),('candidate',True),('baseline_a',False)]):
              begin=torch.npu.Event(enable_timing=True);end=torch.npu.Event(enable_timing=True)
              begin.record()
              batches[enable]()
              end.record();torch.npu.synchronize();values[label]=begin.elapsed_time(end)*1000/100
            rounds.append(values)
          row['rounds_us']=rounds
          row['speedup']=statistics.median([v['baseline_a'] for v in rounds])/statistics.median([v['candidate'] for v in rounds])
          row['paired_speedups']=[statistics.mean([v['baseline_a'],v['baseline_b']])/v['candidate'] for v in rounds]
          row['median_paired_speedup']=statistics.median(row['paired_speedups'])
          row['aa_relative_noise']=[abs(v['baseline_a']/v['baseline_b']-1) for v in rounds]
          row['aa_relative_noise_median']=statistics.median(row['aa_relative_noise'])
          row['aa_relative_noise_max']=max(row['aa_relative_noise'])
          row['performance_interpretation']='Report paired raw rounds against A/A spread; no automatic significance claim.'
          for enable in [False,True]:validate(enable)
          torch.testing.assert_close(inp.cpu(),source,rtol=0,atol=0)
        row['ok']=True
      except Exception:
        row['ok']=False;row['error']=traceback.format_exc()
      records.append(row)
      (out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=records),indent=2))
      print(json.dumps(row),flush=True)
      if not row['ok'] and ('synchronize' in row.get('error','') or 'ACL' in row.get('error','')):break
    return int(any(not row['ok'] for row in records))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--quick',action='store_true');p.add_argument('--benchmark',action='store_true');p.add_argument('--graph',action='store_true');p.add_argument('--dtype',choices=['float32','bfloat16'],default='float32');sys.exit(main(p.parse_args()))
