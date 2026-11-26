"""CPU edge tests: source coordinate reaches signed maximum without wrapping."""
import argparse,json,subprocess,sys,hashlib
from pathlib import Path
import numpy as np
import test_coordinate_width as radix
import test_composite_origins as origins
import test_composite_linearization as t

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
 for bits in (32,64):
  maximum=(1<<(bits-1))-1
  ty=f"tensor<16xi{bits}>";fp="tensor<16xf32>";pt="tensor<16x!tt.ptr<f32>>"
  coordinates=[maximum-15+i for i in range(16)]
  for mask in ("nonnegative","exclude_max","max_only"):
   for operation in ("rem","nested","uniform"):
    case,ir,bindings,_,_=radix.make("near_max_nowrap",bits,"nested" if operation=="nested" else "rem","scalar")
    if operation=="uniform":
     ir=ir.replace(f"%offset = arith.remsi %x, %d : {ty}",f"%one = arith.constant dense<1> : {ty}\n%bounded = arith.maxsi %x, %one : {ty}\n%offset = arith.minsi %bounded, %one : {ty}")
    predicate="slt" if mask=="exclude_max" else "sge"
    bound=0 if mask=="nonnegative" else maximum
    replacement=f"%bound = arith.constant dense<{bound}> : {ty}\n%mask = arith.cmpi {predicate}, %x, %bound : {ty}\n%other = arith.constant dense<-17.0> : {fp}\n%v = tt.load %ptr, %mask, %other : {pt}"
    ir=ir.replace(f"%v = tt.load %ptr : {pt}",replacement)
    valid=[x>=bound if predicate=="sge" else x<bound for x in coordinates]
    addresses=[1 if operation=="uniform" else x%3 if operation=="rem" else (x//3)%2 for x in coordinates]
    expected=np.asarray([t.MEMORY[address] if live else -17. for address,live in zip(addresses,valid)])
    active={address for address,live in zip(addresses,valid) if live}
    actual,read,_=origins.evaluate(ir,case,bindings);np.testing.assert_array_equal(actual,expected);assert set(map(int,read))==active
    for enabled in (False,True):
     name=f"near-max-nowrap-i{bits}-{mask}-{operation}-{'on' if enabled else 'off'}"
     p=subprocess.run([a.opt,f"--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization={'true' if enabled else 'false'}"],input=ir,text=True,capture_output=True)
     row=dict(name=name,bits=bits,mask=mask,operation=operation,composite=enabled,compiler_returncode=p.returncode)
     try:
      assert p.returncode==0,p.stderr
      actual,read,executed=origins.evaluate(p.stdout,case,bindings)
      row.update(actual=np.asarray(actual).tolist(),expected=expected.tolist(),read=sorted(set(map(int,read))))
      np.testing.assert_array_equal(actual,expected);assert set(map(int,read))==active
      row.update(ok=True,status="guarded" if "tts.composite_fallback" in p.stdout else "full" if t.pointer_is_structured(p.stdout) else "fallback",executed_fallback=any(e["fallback"] for e in executed))
     except Exception as e:row.update(ok=False,status="error",error=str(e))
     for label,data in [("input.mlir",ir),("output.mlir",p.stdout),("stderr.txt",p.stderr)]:(out/f"{name}.{label}").write_text(data)
     rows.append(row)
 summary={state:sum(r["status"]==state for r in rows) for state in ("full","guarded","fallback","error")}
 binary=Path(a.opt);manifest=dict(compiler=str(binary),compiler_sha256=hashlib.file_digest(binary.open("rb"),"sha256").hexdigest(),count=len(rows),summary=summary)
 (out/"report.json").write_text(json.dumps(rows,indent=2));(out/"manifest.json").write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
 for row in rows:
  if not row["ok"]:print(row["name"]+": "+row["error"].strip().split("\n")[0])
 return int(any(not r["ok"] for r in rows))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--opt",required=True);p.add_argument("--out",required=True);sys.exit(main(p.parse_args()))

