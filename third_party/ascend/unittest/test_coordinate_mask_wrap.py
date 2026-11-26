"""CPU checks for uniform-load mask existence across signed wrap."""
import argparse,json,subprocess,sys
from pathlib import Path
import numpy as np
import test_coordinate_width as radix
import test_composite_origins as origins
import test_composite_linearization as t

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 for kind in ("double_max_wrap","tile_overflow_masked"):
  for bits in (32,64):
   for sense in ("negative","nonnegative"):
    for other in ("scalar","nan"):
     case,ir,bindings,_,_=radix.make(kind,bits,"rem",other)
     ty=f"tensor<16xi{bits}>"
     ir=ir.replace(f"%offset = arith.remsi %x, %d : {ty}",f"%one = arith.constant dense<1> : {ty}\n%bounded = arith.maxsi %x, %one : {ty}\n%offset = arith.minsi %bounded, %one : {ty}")
     if sense=="negative":ir=ir.replace("arith.cmpi sge, %x, %zero","arith.cmpi slt, %x, %zero")
     maximum=(1<<(bits-1))-1
     x=[radix.wrap(i+(2*maximum if kind=="double_max_wrap" else maximum-7),bits) for i in range(16)]
     valid=np.asarray([v<0 if sense=="negative" else v>=0 for v in x])
     expected=np.full(16,np.nan if other=="nan" else -17.);expected[valid]=t.MEMORY[1]
     actual,read,_=origins.evaluate(ir,case,bindings);np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
     for enabled in (False,True):
      name=f"{kind}-i{bits}-{sense}-{other}-{'on' if enabled else 'off'}"
      p=subprocess.run([a.opt,f"--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization={'true' if enabled else 'false'}"],input=ir,text=True,capture_output=True)
      row=dict(name=name,composite=enabled)
      try:
       assert p.returncode==0,p.stderr
       actual,read,_=origins.evaluate(p.stdout,case,bindings)
       row.update(actual=np.asarray(actual).tolist(),expected=expected.tolist(),read=sorted(set(map(int,read))))
       np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
       assert set(map(int,read))=={1}
       row.update(ok=True)
      except Exception as e:row.update(ok=False,error=str(e))
      for label,data in [("input.mlir",ir),("output.mlir",p.stdout),("stderr.txt",p.stderr)]:(out/f"{name}.{label}").write_text(data)
      rows.append(row)
 (out/"report.json").write_text(json.dumps(rows,indent=2))
 print(json.dumps(dict(count=len(rows),errors=sum(not r["ok"] for r in rows),off_errors=sum(not r["ok"] and not r["composite"] for r in rows),on_errors=sum(not r["ok"] and r["composite"] for r in rows))))
 return int(any(not r["ok"] for r in rows))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--opt",required=True);p.add_argument("--out",required=True);sys.exit(main(p.parse_args()))

