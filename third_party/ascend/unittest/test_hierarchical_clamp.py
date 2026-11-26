"""No-mask and masked clamp around general hierarchical periodic addresses."""
import argparse,json,random,subprocess,sys
from pathlib import Path
import numpy as np
import test_hierarchical_radix as h
import test_composite_linearization as t

def make(rng,family,i):
    # Origin kind and mask presence vary independently (four combinations).
    c,ir,_,_=h.make(rng,family,i//2)
    # Derive expected addresses from the independent original interpreter.
    # Give every lane a load first, then choose both redundant and saturating
    # bounds. This exercises successful guards and their original fallback.
    unmasked=ir.replace('%ptr, %mask, %other','%ptr')
    _,addresses=t.numerical_eval(unmasked,c)
    lower=int(np.min(addresses));upper=int(np.max(addresses))
    if i%3==0:lower=0
    elif i%3==1:upper=lower+(upper-lower)//2
    else:lower+=(upper-lower)//2
    ty=f'tensor<{c.block}xi{c.bits}>';pt=f'tensor<{c.block}x!tt.ptr<f32>>'
    addition=f'%clo = arith.constant dense<{lower}> : {ty}\n%chi = arith.constant dense<{upper}> : {ty}\n%cl = arith.maxsi %offset, %clo : {ty}\n%clamped = arith.minsi %cl, %chi : {ty}\n'
    ir=ir.replace('%ps = tt.splat',addition+'%ps = tt.splat').replace('%ps, %offset :','%ps, %clamped :')
    if i%2:ir=ir.replace('%ptr, %mask, %other','%ptr')
    expected,reads=t.numerical_eval(ir,c)
    return c,ir,expected,set(map(int,reads))

def main(a):
    rng=random.Random(5942026);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for family in ['quotient_mod','dropped_digit','periodic_gather','permutation','reverse_digit','quotient']:
      for i in range(a.count):
        c,ir,expected,addresses=make(rng,family,i);row=dict(family=family,index=i,has_mask=not bool(i%2))
        p=subprocess.run([a.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
        try:
          assert p.returncode==0,p.stderr
          actual,read=t.numerical_eval(p.stdout,c)
          np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
          assert set(map(int,read))==addresses,'active address set changed'
          row.update(ok=True,status='guarded' if 'tts.composite_fallback' in p.stdout else 'full' if t.pointer_is_structured(p.stdout) else 'fallback')
        except Exception as e:row.update(ok=False,status='error',error=str(e))
        if not row['ok'] or i<3:
          (out/f'{family}-{i}.input.mlir').write_text(ir);(out/f'{family}-{i}.output.mlir').write_text(p.stdout)
        rows.append(row)
      print(family,{s:sum(r['family']==family and r['status']==s for r in rows) for s in ['full','guarded','fallback','error']},flush=True)
    (out/'report.json').write_text(json.dumps(rows,indent=2));return int(any(not r['ok'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=200);sys.exit(main(p.parse_args()))
