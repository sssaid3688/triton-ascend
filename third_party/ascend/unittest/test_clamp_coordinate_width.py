"""D=1 pre-clamp original-width proof regression; CPU only, independent modular oracle."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
import test_coordinate_width as base
import test_composite_origins as origins
import test_composite_linearization as t

def xvalues(kind,bits):
 narrow=32 if kind=='narrow_ext_wrap' else bits;M=(1<<(narrow-1))-1
 if kind=='narrow_ext_wrap':a=M-7;z=1<<31
 elif kind=='double_max_wrap':a=M;z=M
 elif kind=='tile_overflow_masked':a=M-7;z=0
 elif kind=='nowrap':a=13;z=5
 elif kind=='near_max_nowrap':a=M-15;z=0
 elif kind=='dynamic_modular_nowrap':a=-(1<<(bits-1));z=a+7
 else:raise ValueError(kind)
 return [base.wrap(base.wrap(i+a,narrow)+z,bits) for i in range(16)]

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);binary=Path(a.opt);before=hashlib.sha256(binary.read_bytes()).hexdigest();rows=[]
 families=[('narrow_ext_wrap',64)]+[(k,b) for b in (32,64) for k in ['double_max_wrap','tile_overflow_masked','nowrap','near_max_nowrap','dynamic_modular_nowrap']]
 for kind,bits in families:
  for low,high in [(3,7),(3,27),(1,1)]:
   for other in (['scalar','nan'] if kind in ['double_max_wrap','tile_overflow_masked'] else ['scalar']):
    case,ir,bindings,_,_=base.make(kind,bits,'div',other)
    ty=f'tensor<16xi{bits}>'
    old=next(line for line in ir.splitlines() if line.startswith('%offset = '))
    replacement=f'%clo = arith.constant dense<{low}> : {ty}\n%chi = arith.constant dense<{high}> : {ty}\n%preclamp = arith.maxsi %x, %clo : {ty}\n%offset = arith.minsi %preclamp, %chi : {ty}'
    ir=ir.replace(old,replacement)
    x=xvalues(kind,bits);valid=np.array([v>=0 if kind in ['double_max_wrap','tile_overflow_masked'] else True for v in x]);addresses=np.array([min(max(v,low),high) for v in x]);expected=np.full(16,np.nan if other=='nan' else -17.);expected[valid]=t.MEMORY[addresses[valid]]
    original,read,_=origins.evaluate(ir,case,bindings);np.testing.assert_allclose(original,expected,rtol=0,atol=0,equal_nan=True);assert set(map(int,read))==set(map(int,addresses[valid]))
    for enabled in [False,True]:
     key=f'{kind}-i{bits}-clamp{low}_{high}-{other}-'+('on' if enabled else 'off')
     cmd=[str(binary),'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization='+str(enabled).lower()]
     p=subprocess.run(cmd,input=ir,text=True,capture_output=True)
     row=dict(name=key,compiler_rc=p.returncode,kind=kind,bits=bits,lower=low,upper=high,other=other,composite=enabled)
     try:
      assert p.returncode==0,p.stderr
      actual,read,executed=origins.evaluate(p.stdout,case,bindings)
      np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True);assert set(map(int,read))==set(map(int,addresses[valid]))
      row.update(ok=True,executed_fallback=any(e['fallback'] for e in executed),read=sorted(set(map(int,read))),status='guarded' if 'tts.composite_fallback' in p.stdout else 'full' if t.pointer_is_structured(p.stdout) else 'fallback')
     except Exception as error:row.update(ok=False,error=str(error),status='error')
     for suffix,text in [('input.mlir',ir),('output.mlir',p.stdout),('stderr.txt',p.stderr),('bindings.json',json.dumps(bindings))]:(out/(key+'.'+suffix)).write_text(text)
     rows.append(row)
 after=hashlib.sha256(binary.read_bytes()).hexdigest();assert before==after
 report=dict(compiler=str(binary),compiler_sha256=after,scope='CPU IR interpretation against modular-coordinate reference; no NPU',count=len(rows),ok=all(r['ok'] for r in rows),counts={s:sum(r['status']==s for r in rows) for s in ['full','guarded','fallback','error']},rows=rows)
 (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}));
 for row in rows:
  if not row['ok']:print(row['name'],row['error'][:300])
 return 0 if report['ok'] else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);raise SystemExit(main(p.parse_args()))
