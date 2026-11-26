"""Wide i64 scalar origin boundaries after a guarded narrow i32 add; CPU only."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import test_mixed_width_composite_origins as base
import test_composite_origins as interpreter
import test_composite_linearization as t
from test_segmented_linearization import Case

def source(b,mask,family):
 ir=base.source('cast_after',mask,family,b).replace('%shift: i32','%shift: i64')
 ir=ir.replace('%origin64 = arith.extsi %shift : i32 to i64\n','').replace('tt.splat %origin64 : i64','tt.splat %shift : i64')
 ir=ir.replace('%limit32 = arith.addi %shift, %n : i32\n%limit64 = arith.extsi %limit32 : i32 to i64','%n64 = arith.extsi %n : i32 to i64\n%limit64 = arith.addi %shift, %n64 : i64')
 return ir

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);assert not (out/'report.json').exists()
 lo=-(1<<63);hi=(1<<63)-1;small_lo=-(1<<31);small_hi=(1<<31)-1
 samples=[('zero',0,0,64),('positive',1,7,64),('negative_narrow',-16,32,64),('wide_max',0,hi,32),('wide_max_near',0,hi-31,32),('wide_min',0,lo,32),('wide_modular_positive',small_lo,lo,32),('wide_modular_negative',small_hi,hi,32),('narrow_wrap',small_hi-7,-small_hi+64,128),('mask_wide_underflow',0,lo,-32)]
 before={label:base.sha(opt) for label,opt in [('old',a.reference_opt),('new',a.opt)]};rows=[]
 for b in [1,16,31]:
  for mask in ['none','upper','both']:
   for family in base.FAMILIES:
    key=f'B{b}-{mask}-{family}';folder=out/key;folder.mkdir();ir=source(b,mask,family);(folder/'input.mlir').write_text(ir);versions={};row=dict(name=key,runs=[])
    try:
     for label,opt,on in [('old_off',a.reference_opt,False),('old_on',a.reference_opt,True),('new_off',a.opt,False),('new_on',a.opt,True)]:
      proc=subprocess.run([opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization='+str(on).lower(),'--canonicalize','--cse'],input=ir,text=True,capture_output=True);(folder/(label+'.mlir')).write_text(proc.stdout);(folder/(label+'.stderr')).write_text(proc.stderr);assert proc.returncode==0,proc.stderr;versions[label]=proc.stdout
     assert versions['old_off']==versions['new_off'],'Off changed'
     for name,narrow,wide,n in samples:
      x=[base.wrap(base.wrap(i+narrow)+wide,64) for i in range(b)];limit=base.wrap(wide+n,64);valid=np.array([True if mask=='none' else v<limit and (mask!='both' or v>=0) for v in x]);offset=[]
      for v in x:
       q=base.trunc(v,7)
       offset.append(min(max(q,2),13) if family=='clamp' else 16+v-q*7 if family=='rem' else 16+q-base.trunc(q,5)*5)
      expected=np.full(b,np.nan if mask=='both' else -17.);expected[valid]=t.MEMORY[np.array(offset,dtype=np.int64)[valid]];legal=set(np.array(offset)[valid].tolist())
      args=[0,narrow,wide,n,0];bindings=dict(zip(['%p','%a','%shift','%n','%extra'],args));bindings.update({f'%arg{k}':v for k,v in enumerate(args)});run=dict(name=name)
      for label,code in [('source',ir)]+list(versions.items()):
       actual,reads,executed=interpreter.evaluate(code,Case(block=b,bits=64),bindings);np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True);assert set(map(int,reads))==legal,(label,'address set mismatch')
       if label=='new_on':run['executed_fallback']=any(e['fallback'] for e in executed)
      row['runs'].append(run)
     row['ok']=True
    except Exception as e:row.update(ok=False,error=f'{type(e).__name__}: {e}');print('FAILED',key,row['error'][:300],flush=True)
    rows.append(row)
 after={label:base.sha(opt) for label,opt in [('old',a.reference_opt),('new',a.opt)]};report=dict(ok=before==after and all(r['ok'] for r in rows),compiler_sha256=after,compiler_unchanged=before==after,count=len(rows),runtime_bindings=sum(len(r['runs']) for r in rows),scope='CPU interpretation of original and four compiler variants; narrow tensor wrap and opaque wide scalar/mask modular arithmetic',script_sha256=base.sha(__file__),rows=rows);(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}));return int(not report['ok'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--reference-opt',required=True);p.add_argument('--out',required=True);raise SystemExit(main(p.parse_args()))
