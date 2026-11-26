# A mask empty only under an origin guard must retain its real fallback.
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import test_composite_origins as origins
from test_segmented_linearization import Case,MEMORY

def make(bits,other):
    b=16;ty=f'tensor<{b}xi{bits}>';fp=f'tensor<{b}xf32>';pt=f'tensor<{b}x!tt.ptr<f32>>';bt=f'tensor<{b}xi1>'
    names=['%p','%first','%second','%third','%lower','%upper']
    lines=['module { tt.func public @test(%p: !tt.ptr<f32>, '+', '.join(n+f': i{bits}' for n in names[1:])+f') -> {fp} {{',f'%r32 = tt.make_range {{start = 0 : i32, end = {b} : i32}} : tensor<{b}xi32>']
    lane='%r32'
    if bits==64:lines += [f'%r = arith.extsi %r32 : tensor<{b}xi32> to {ty}'];lane='%r'
    for name in ['first','second','third','lower','upper']:lines.append(f'%s_{name} = tt.splat %{name} : i{bits} -> {ty}')
    lines += [f'%x0 = arith.addi {lane}, %s_first : {ty}',f'%x1 = arith.addi %x0, %s_second : {ty}',f'%x = arith.addi %x1, %s_third : {ty}',f'%d = arith.constant dense<3> : {ty}',f'%period = arith.constant dense<7> : {ty}',f'%q = arith.divsi %x, %d : {ty}',f'%address = arith.remsi %q, %period : {ty}',f'%minus_one = arith.constant dense<-1> : {ty}',f'%zero = arith.constant dense<0> : {ty}',f'%m0 = arith.cmpi sge, %x, %minus_one : {ty}',f'%m1 = arith.cmpi slt, %x, %zero : {ty}',f'%m2 = arith.cmpi sge, %x, %s_lower : {ty}',f'%m3 = arith.cmpi slt, %x, %s_upper : {ty}',f'%m01 = arith.andi %m0, %m1 : {bt}',f'%m23 = arith.andi %m2, %m3 : {bt}',f'%mask = arith.andi %m01, %m23 : {bt}',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, %address : {pt}, {ty}']
    if other=='tensor':lines += [f'%rf = arith.sitofp {lane} : {ty} to {fp}',f'%quarter = arith.constant dense<0.25> : {fp}',f'%v0 = arith.mulf %rf, %quarter : {fp}',f'%negative = arith.constant dense<-17.0> : {fp}',f'%other = arith.addf %v0, %negative : {fp}']
    else:lines += [f'%other = arith.constant dense<{"0x7FC00000" if other=="nan" else "-17.0"}> : {fp}']
    lines += [f'%v = tt.load %ptr, %mask, %other : {pt}',f'tt.return %v : {fp}','} }'];return '\n'.join(lines),names

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for bits in [32,64]:
      for other in ['scalar','nan','tensor']:
       ir,names=make(bits,other)
       for flag in ['false','true']:
        run=subprocess.run([a.opt,f'--triton-to-structured=optimize-dynamic-offset={flag} enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
        name=f'i{bits}-{other}-{flag}';(out/(name+'.input.mlir')).write_text(ir);(out/(name+'.output.mlir')).write_text(run.stdout)
        for origin in [-3,-1,0,1,128,(1<<(bits-1))-4]:
         for low,high in [(-1,0),(0,0),(-3,3)]:
          row=dict(name=name,origin=origin,lower=low,upper=high)
          values=[0,-875,1143,origin-268,low,high];bindings=dict(zip(names,values));bindings.update({f'%arg{i}':v for i,v in enumerate(values)})
          try:
            assert run.returncode==0,run.stderr
            x=np.array([origins.wrap(origin+i,bits) for i in range(16)],dtype=np.int64);valid=(x>=-1)&(x<0)&(x>=low)&(x<high)
            expected=-17+np.arange(16)*.25 if other=='tensor' else np.full(16,np.nan if other=='nan' else -17.);expected[valid]=MEMORY[0]
            for program in [ir,run.stdout]:
              actual,read,executed=origins.evaluate(program,Case(block=16,bits=bits),bindings)
              np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True);assert set(map(int,read))==({0} if valid.any() else set())
            assert 'tts.composite_fallback' in run.stdout,'guarded-empty candidate not emitted'
            fallback=any(x['fallback'] for x in executed)
            if origin>=0 and origin+15<(1<<(bits-1)):assert not fallback and not len(read),'nonnegative guard did not select empty candidate'
            if origin in [-3,-1]:assert fallback,'negative origin incorrectly eliminated unconditionally'
            row.update(ok=True,executed_fallback=fallback)
          except Exception as e:row.update(ok=False,error=str(e))
          rows.append(row)
    (out/'report.json').write_text(json.dumps(rows,indent=2));(out/'manifest.json').write_text(json.dumps(dict(binary_sha256=hashlib.sha256(Path(a.opt).read_bytes()).hexdigest()),indent=2));print(dict(total=len(rows),passed=sum(r['ok'] for r in rows)));return int(any(not r['ok'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);raise SystemExit(main(p.parse_args()))
