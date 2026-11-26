"""Guarded signed-widening origin normalization; no device execution."""
import argparse,collections,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import test_composite_linearization as t
import test_composite_origins as interpreter
from test_segmented_linearization import Case

def wrap(v,b=32):return (int(v)+(1<<(b-1)))%(1<<b)-(1<<(b-1))
def trunc(v,d):return (abs(v)//d)*(1 if v>=0 else -1)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
FORMS=['cast_after','cast_before','single_origin','aligned_origin','narrow_multi','nonzero_range']
MASKS=['none','upper','both','contradiction']
FAMILIES=['clamp','rem','nested']
SAMPLES=[('positive',0,1,64,3),('positive_offset',1,5,128,3),('negative_narrow',-16,32,128,3),
 ('narrow_min',-(1<<31),(1<<31)-1,32,3),('narrow_nearmax_safe',(1<<31)-32,-(1<<31)+64,128,3),
 ('narrow_wrap',(1<<31)-8,-(1<<31)+64,128,3),('narrow_max',(1<<31)-1,17,128,3),
 ('mask_rhs_wrap',0,(1<<31)-1,32,3),('mask_rhs_underflow',0,-(1<<31),-32,3),
 ('negative_wide',1,-32,16,3),('scalar_modular_sum',(1<<31)-1,(1<<31)-1,32,64),
 ('empty',0,1,0,3)]

def source(form,mask,family,b):
 ty=f'tensor<{b}xi32>';wide=f'tensor<{b}xi64>';fp=f'tensor<{b}xf32>';pt=f'tensor<{b}x!tt.ptr<f32>>';bt=f'tensor<{b}xi1>'
 lines=[f'module {{ tt.func @test(%p: !tt.ptr<f32>, %a: i32, %shift: i32, %n: i32, %extra: i32) -> {fp} {{']
 start=16 if form=='nonzero_range' else 0
 lines += [f'%r = tt.make_range {{start = {start} : i32, end = {start+b} : i32}} : {ty}']
 origin='%a'
 if form=='aligned_origin':lines += [f'%block = arith.constant {b} : i32','%pid_offset = arith.muli %a, %block : i32'];origin='%pid_offset'
 if form=='cast_before':
  lines += [f'%r64 = arith.extsi %r : {ty} to {wide}',f'%a64 = arith.extsi {origin} : i32 to i64',f'%as64 = tt.splat %a64 : i64 -> {wide}',f'%partial = arith.addi %r64, %as64 : {wide}']
 else:
  lines += [f'%as32 = tt.splat {origin} : i32 -> {ty}',f'%partial32 = arith.addi %r, %as32 : {ty}'];value='%partial32'
  if form=='narrow_multi':lines += [f'%bs32 = tt.splat %shift : i32 -> {ty}',f'%combined32 = arith.addi %partial32, %bs32 : {ty}'];value='%combined32'
  if form=='nonzero_range':lines += [f'%negone = arith.constant dense<-1> : {ty}',f'%adjusted32 = arith.addi %partial32, %negone : {ty}'];value='%adjusted32'
  lines += [f'%partial = arith.extsi {value} : {ty} to {wide}']
 if form=='single_origin':lines += [f'%wide_origin = arith.constant dense<5> : {wide}']
 else:
  scalar='%extra' if form=='narrow_multi' else '%shift'
  lines += [f'%origin64 = arith.extsi {scalar} : i32 to i64',f'%wide_origin = tt.splat %origin64 : i64 -> {wide}']
 lines += [f'%x = arith.addi %partial, %wide_origin : {wide}',f'%seven = arith.constant dense<7> : {wide}']
 if family=='clamp':lines += [f'%q = arith.divsi %x, %seven : {wide}',f'%low = arith.constant dense<2> : {wide}',f'%high = arith.constant dense<13> : {wide}',f'%qlo = arith.maxsi %q, %low : {wide}',f'%offset = arith.minsi %qlo, %high : {wide}']
 else:
  value='%x';divisor='%seven'
  if family=='nested':lines += [f'%q = arith.divsi %x, %seven : {wide}',f'%five = arith.constant dense<5> : {wide}'];value='%q';divisor='%five'
  lines += [f'%rem = arith.remsi {value}, {divisor} : {wide}',f'%bias = arith.constant dense<16> : {wide}',f'%offset = arith.addi %rem, %bias : {wide}']
 lines += [f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, %offset : {pt}, {wide}']
 if mask=='none':lines += [f'%v = tt.load %ptr : {pt}']
 else:
  lines += ['%limit32 = arith.addi %shift, %n : i32','%limit64 = arith.extsi %limit32 : i32 to i64',f'%limit = tt.splat %limit64 : i64 -> {wide}',f'%upper = arith.cmpi slt, %x, %limit : {wide}',f'%zero = arith.constant dense<0> : {wide}'];m='%upper'
  if mask in ['both','contradiction']:
   lines += [f'%lower = arith.cmpi sge, %x, %zero : {wide}'];upper='%upper'
   if mask=='contradiction':lines += [f'%impossible = arith.cmpi slt, %x, %zero : {wide}'];upper='%impossible'
   lines += [f'%valid = arith.andi %lower, {upper} : {bt}'];m='%valid'
  other='0x7FC00000' if mask=='both' else '-17.0'
  lines += [f'%other = arith.constant dense<{other}> : {fp}',f'%v = tt.load %ptr, {m}, %other : {pt}']
 lines += [f'tt.return %v : {fp}','} }'];return '\n'.join(lines)+'\n'

def oracle(form,mask,family,b,sample):
 name,a,shift,n,extra=sample;start=16 if form=='nonzero_range' else 0;origin=wrap(a*b) if form=='aligned_origin' else a
 xs=[]
 for lane in range(start,start+b):
  v=lane+origin if form=='cast_before' else wrap(lane+origin)
  if form=='narrow_multi':v=wrap(v+shift)
  if form=='nonzero_range':v=wrap(v-1)
  v=wrap(v+(5 if form=='single_origin' else extra if form=='narrow_multi' else shift),64);xs.append(v)
 limit=wrap(shift+n);valid=np.array([True if mask=='none' else False if mask=='contradiction' else x<limit and (mask!='both' or x>=0) for x in xs])
 address=[]
 for x in xs:
  if family=='clamp':v=min(max(trunc(x,7),2),13)
  elif family=='rem':v=16+x-trunc(x,7)*7
  else:q=trunc(x,7);v=16+q-trunc(q,5)*5
  address.append(v)
 expected=np.full(b,np.nan if mask=='both' else -17.);expected[valid]=t.MEMORY[np.array(address,dtype=np.int64)[valid]]
 args=[0,a,shift,n,extra];bindings={k:v for k,v in zip(['%p','%a','%shift','%n','%extra'],args)};bindings.update({f'%arg{k}':v for k,v in enumerate(args)})
 return expected,set(np.array(address)[valid].tolist()),bindings

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if (out/'report.json').exists():raise RuntimeError('Refuse overwrite')
 before={k:sha(v) for k,v in [('reference',a.reference_opt),('candidate',a.opt)]};rows=[];programs=0
 for b in [16,31]:
  for form in FORMS:
   for mask in MASKS:
    for family in FAMILIES:
     key=f'{form}-{mask}-{family}-B{b}';folder=out/key;folder.mkdir();ir=source(form,mask,family,b);(folder/'input.mlir').write_text(ir);versions={}
     row=dict(name=key,form=form,mask=mask,family=family,block=b,runs=[])
     try:
      for label,opt,on in [('old_off',a.reference_opt,False),('old_on',a.reference_opt,True),('new_off',a.opt,False),('new_on',a.opt,True)]:
       p=subprocess.run([opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization='+str(on).lower(),'--canonicalize','--cse'],input=ir,text=True,capture_output=True);programs+=1
       (folder/(label+'.mlir')).write_text(p.stdout);(folder/(label+'.stderr')).write_text(p.stderr);assert p.returncode==0,p.stderr;versions[label]=p.stdout
      assert versions['old_off']==versions['new_off'],'Off IR changed'
      if form in ['single_origin','cast_before']:assert versions['old_on']==versions['new_on'],'existing single-origin/cast-before On IR changed'
      for sample in SAMPLES:
       expected,legal,bindings=oracle(form,mask,family,b,sample);case=Case(block=b,bits=64);run=dict(sample=sample[0])
       for label,code in [('source',ir)]+list(versions.items()):
        value,reads,executed=interpreter.evaluate(code,case,bindings);np.testing.assert_allclose(value,expected,rtol=0,atol=0,equal_nan=True);assert set(map(int,reads))==legal,(label,'address set mismatch')
        if label=='new_on':run.update(executed_fallback=any(x['fallback'] for x in executed),candidate_present='tts.composite' in code,loads=len(executed))
       if form in ['cast_after','aligned_origin'] and mask=='none' and sample[0]=='positive' and family=='clamp':
        assert run['candidate_present'] and not run['executed_fallback'],'core nonwrapping mixed-origin input did not execute candidate'
       row['runs'].append(run)
      row.update(ok=True,old_on_equal_new_on=versions['old_on']==versions['new_on'])
     except Exception as e:row.update(ok=False,error=f'{type(e).__name__}: {e}')
     rows.append(row)
     if not row['ok']:print('FAILED',key,row['error'][:300],flush=True)
 after={k:sha(v) for k,v in [('reference',a.reference_opt),('candidate',a.opt)]}
 report=dict(ok=before==after and all(r['ok'] for r in rows),compiler_sha256=after,compiler_unchanged=before==after,source_cases=len(rows),compile_runs=programs,runtime_bindings=sum(len(r['runs']) for r in rows),version_checks_per_binding=5,scope='CPU original and four compiled IR variants; exact modular scalar-mask and narrow-lane oracle; no NPU',script_sha256=sha(__file__),rows=rows)
 (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}));return int(not report['ok'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--reference-opt',required=True);p.add_argument('--out',required=True);raise SystemExit(main(p.parse_args()))
