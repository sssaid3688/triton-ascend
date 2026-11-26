"""Device gates for exact masks, other, transposes, empty domains and stores."""
import argparse,hashlib,json,sys,traceback,time
from pathlib import Path
import torch,torch_npu,triton
import triton.language as tl
import triton._C.libtriton as native

@triton.jit
def interval_kernel(P,O,LOW,HIGH,YLOW,YHIGH,PERIOD:tl.constexpr,BX:tl.constexpr,BY:tl.constexpr,TRANS:tl.constexpr,NAN:tl.constexpr):
    x=tl.arange(0,BX)[:,None];y=tl.arange(0,BY)[None,:]
    offset=(x%PERIOD)*(BY+3)+y
    mask=(x>=LOW)&(x<HIGH)&(y>=YLOW)&(y<YHIGH)
    other=tl.full((BX,BY),float('nan'),tl.float32) if NAN else x.to(tl.float32)*.25+y.to(tl.float32)*.5-17.
    if TRANS:
        v=tl.load((P+offset).trans(1,0),mask.trans(1,0),other.trans(1,0))
        tl.store(O+(x*BY+y).trans(1,0),v)
    else:
        v=tl.load(P+offset,mask,other)
        tl.store(O+x*BY+y,v)

@triton.jit
def boundary_kernel(P,O,LOW,HIGH,SHIFT:tl.constexpr,D:tl.constexpr,L:tl.constexpr,U:tl.constexpr,B:tl.constexpr,I64:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=i.to(tl.int64)+SHIFT if I64 else i+SHIFT
    address=tl.minimum(tl.maximum(x//D,L),U)
    value=tl.load(P+address,(x>=LOW)&(x<HIGH),other=-17.+i.to(tl.float32)*.25)
    tl.store(O+i,value)

@triton.jit
def partial_radix_kernel(P,O,LOW,HIGH,F:tl.constexpr,P0:tl.constexpr,Q:tl.constexpr,B:tl.constexpr):
    x=tl.program_id(0)*B+tl.arange(0,B)
    offset=x%F+F*((x//(F*P0))%Q)+F*Q*((x//F)%P0)+F*P0*Q*(x//(F*P0*Q))
    value=tl.load(P+offset,(x>=LOW)&(x<HIGH),other=-17.+x.to(tl.float32)*.25)
    tl.store(O+x,value)

@triton.jit
def store_kernel(O,LOW,HIGH,B:tl.constexpr,CLAMP:tl.constexpr):
    x=tl.arange(0,B)
    address=tl.minimum(tl.maximum(x,0),B-1 if CLAMP==0 else B//2-1)
    # Duplicate-address stores have identical values; a fallback remains legal.
    value=x.to(tl.float32)+.5 if CLAMP==0 else tl.full((B,),3.,tl.float32)
    tl.store(O+address,value,(x>=LOW)&(x<HIGH))

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    from composite_test_resources import wait_exclusive
    wait_exclusive('composite_edges_npu',out)
    torch.npu.set_device(0);torch.set_num_threads(1)
    cases=[]
    for trans in [False,True]:
      for low,high,yl,yh,nan in [(13,19,1,7,False),(31,32,7,8,True),(9,9,0,8,False),(0,32,0,8,False),(17,18,2,3,False)]:
        cases.append(('interval',dict(low=low,high=high,ylow=yl,yhigh=yh,period=16,bx=32,by=8,trans=trans,nan=nan)))
    for case in [dict(low=36,high=43,shift=36,d=7,l=5,u=7,b=16,i64=True),dict(low=3,high=97,shift=1,d=7,l=4,u=10,b=128,i64=False),dict(low=0,high=16770,shift=0,d=130,l=0,u=128,b=1024,i64=False),dict(low=5,high=5,shift=1,d=129,l=0,u=1,b=32,i64=True)]:
        cases.append(('boundary',case))
    for low,high in [(1,1023),(63,65),(65,67),(511,513),(1024,1024),(0,1024)]:
        cases.append(('radix',dict(low=low,high=high,f=64,p=12,q=129,b=1024)))
    for low,high,clamp in [(1,127,0),(0,128,0),(0,0,0),(1,127,1)]:
        cases.append(('store',dict(low=low,high=high,b=128,clamp=clamp)))
    if a.transpose_only:cases=[(k,c) for k,c in cases if c.get('trans')]
    rows=[]
    for kind,c in cases:
      row=dict(kind=kind,case=c,versions={});name=f'{kind}_{len(rows):02}'
      try:
        if kind=='interval':
            x=torch.arange(c['bx'],dtype=torch.int64)[:,None];y=torch.arange(c['by'],dtype=torch.int64)[None,:]
            address=(x%c['period'])*(c['by']+3)+y;mask=(x>=c['low'])&(x<c['high'])&(y>=c['ylow'])&(y<c['yhigh'])
            other=torch.full(address.shape,float('nan')) if c['nan'] else x.float()*.25+y.float()*.5-17.
            size=c['period']*(c['by']+3);n=c['bx']*c['by']
        elif kind=='boundary':
            n=triton.cdiv(max(1,c['high']-c['shift']),c['b'])*c['b'];i=torch.arange(n,dtype=torch.int64);x=i+c['shift']
            address=(x//c['d']).clamp(c['l'],c['u']);mask=(x>=c['low'])&(x<c['high']);other=-17.+i.float()*.25;size=c['u']+1
        elif kind=='radix':
            n=c['b'];x=torch.arange(n,dtype=torch.int64);f,p,q=c['f'],c['p'],c['q']
            address=x%f+f*((x//(f*p))%q)+f*q*((x//f)%p)+f*p*q*(x//(f*p*q));mask=(x>=c['low'])&(x<c['high']);other=-17.+x.float()*.25;size=f*p*q
        else:n=c['b'];size=1
        source=(torch.arange(size,dtype=torch.int64)*37%10007).float()/16;inp=source.npu()
        if kind!='store':expected=torch.where(mask,source[address],other).flatten()
        else:
            expected=torch.full((n,),-12345.)
            for x in range(c['low'],c['high']):expected[min(x,n-1 if c['clamp']==0 else n//2-1)]=x+.5 if c['clamp']==0 else 3.
        for enable in ([True] if a.candidate_only else [False,True]):
            output=torch.full((n+32,),-12345.,device='npu')
            meta=dict(optimize_dynamic_offset=True,enable_composite_index_linearization=enable,enable_mask_fallback_conversion=False)
            start=time.perf_counter()
            if kind=='interval':kernel=interval_kernel[(1,)](inp,output,c['low'],c['high'],c['ylow'],c['yhigh'],PERIOD=c['period'],BX=c['bx'],BY=c['by'],TRANS=c['trans'],NAN=c['nan'],**meta)
            elif kind=='boundary':kernel=boundary_kernel[(n//c['b'],)](inp,output,c['low'],c['high'],SHIFT=c['shift'],D=c['d'],L=c['l'],U=c['u'],B=c['b'],I64=c['i64'],**meta)
            elif kind=='radix':kernel=partial_radix_kernel[(1,)](inp,output,c['low'],c['high'],F=c['f'],P0=c['p'],Q=c['q'],B=c['b'],**meta)
            else:kernel=store_kernel[(1,)](output,c['low'],c['high'],B=c['b'],CLAMP=c['clamp'],**meta)
            torch.npu.synchronize();elapsed=time.perf_counter()-start
            folder=out/name/str(enable);folder.mkdir(parents=True,exist_ok=True)
            for stage in ['ttir','ttadapter','bcmlir']:
                if isinstance(kernel.asm.get(stage),str):(folder/(stage+'.mlir')).write_text(kernel.asm[stage])
            actual=output.cpu();torch.testing.assert_close(actual[:n],expected,rtol=0,atol=0,equal_nan=True)
            assert bool((actual[n:]==-12345.).all()),'guard region modified'
            adapter=kernel.asm.get('ttadapter','')
            row['versions'][str(enable)]=dict(ok=True,first_launch_s=elapsed,indirect_load_calls=sum('call @triton_indirect_load' in line for line in adapter.splitlines()),indirect_store_calls=sum('call @triton_indirect_store' in line for line in adapter.splitlines()),memref_copy=adapter.count('memref.copy'),ir=str(folder))
        row['ok']=True
      except Exception:row.update(ok=False,error=traceback.format_exc())
      rows.append(row);(out/'report.json').write_text(json.dumps(dict(native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),rows=rows),indent=2));print(json.dumps(row),flush=True)
      if not row['ok'] and any(s in row.get('error','') for s in ['ACL_ERROR','507','synchronize']):break
    return int(any(not row['ok'] for row in rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--candidate-only',action='store_true');p.add_argument('--transpose-only',action='store_true');sys.exit(main(p.parse_args()))
