"""CPU micro-regressions for i1 scalar casts and low-zero-bit range inference."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import test_composite_origins as origins
import test_composite_linearization as t
from test_segmented_linearization import Case

def wrap(n,bits):
 return (int(n)+(1<<(bits-1)))%(1<<bits)-(1<<(bits-1))
def div(n,d):
 return (abs(int(n))//d)*(1 if n>=0 else -1)
def make(kind,bits,value,negative_mask=False):
 block=16;ty=f"tensor<16xi{bits}>";fp="tensor<16xf32>";pt="tensor<16x!tt.ptr<f32>>"
 isflag=kind.startswith("flag_");argtype="i1" if isflag else f"i{bits}"
 args=[("%p","!tt.ptr<f32>",0),("%length","i32",16),("%input",argtype,value)]
 ls=["module { tt.func public @test("+", ".join(n+": "+typ for n,typ,_ in args)+f") -> {fp} {{"]
 if kind=="flag_ext":
  ls.append(f"%origin = arith.extsi %input : i1 to i{bits}");origin=value
 elif kind=="flag_index":
  ls += ["%index = arith.index_cast %input : i1 to index",f"%origin = arith.index_cast %index : index to i{bits}"];origin=value
 elif kind=="flag_ext_chain":
  assert bits==64
  ls += ["%narrow = arith.extsi %input : i1 to i32","%origin = arith.extsi %narrow : i32 to i64"];origin=value
 elif kind=="const_zero":
  ls.append(f"%origin = arith.constant 0 : i{bits}");origin=0
 elif kind=="mul_zero":
  ls += [f"%zero_scalar = arith.constant 0 : i{bits}",f"%origin = arith.muli %input, %zero_scalar : i{bits}"];origin=0
 elif kind=="q_equals_width":
  ls += [f"%minimum = arith.constant {-1<<(bits-1)} : i{bits}",f"%two = arith.constant 2 : i{bits}",f"%partial = arith.muli %input, %minimum : i{bits}",f"%origin = arith.muli %partial, %two : i{bits}"];origin=0
 elif kind=="power2_wrapped":
  ls += [f"%factor = arith.constant 16 : i{bits}",f"%origin = arith.muli %input, %factor : i{bits}"];origin=wrap(value*16,bits)
 else:raise ValueError(kind)
 ls += ["%r32 = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>"]
 lane="%r32"
 if bits==64:ls.append("%r = arith.extsi %r32 : tensor<16xi32> to tensor<16xi64>");lane="%r"
 ls += [f"%start = tt.splat %origin : i{bits} -> {ty}",f"%x = arith.addi %start, {lane} : {ty}",
        f"%three = arith.constant dense<3> : {ty}",f"%one = arith.constant dense<1> : {ty}",
        f"%rem = arith.remsi %x, %three : {ty}",f"%offset = arith.addi %rem, %one : {ty}",
        f"%zero = arith.constant dense<0> : {ty}",f"%mask = arith.cmpi {'slt' if negative_mask else 'sge'}, %x, %zero : {ty}",
        f"%ps = tt.splat %p : !tt.ptr<f32> -> {pt}",f"%ptr = tt.addptr %ps, %offset : {pt}, {ty}",
        f"%other = arith.constant dense<-17.0> : {fp}",f"%v = tt.load %ptr, %mask, %other : {pt}",f"tt.return %v : {fp}","} }"]
 x=[wrap(origin+i,bits) for i in range(block)]
 valid=[n<0 if negative_mask else n>=0 for n in x]
 address=[n-div(n,3)*3+1 for n in x]
 expected=np.full(block,-17.);active={int(n) for n,v in zip(address,valid) if v}
 assert all(0<=n<len(t.MEMORY) for n in active)
 for i in range(block):
  if valid[i]:expected[i]=t.MEMORY[address[i]]
 bindings={n:v for n,_,v in args};bindings.update({f"%arg{i}":v for i,(_,_,v) in enumerate(args)})
 return Case(block=16,bits=bits),"\n".join(ls),bindings,expected,active

def main(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);cases=[];rows=[];cache={}
 for bits in (32,64):
  for kind in ("flag_ext","flag_index")+(("flag_ext_chain",) if bits==64 else ()):
   for flag in (0,-1):
    for negative in (False,True):cases.append((kind,bits,flag,negative))
  maximum=(1<<(bits-1))-1
  for kind in ("const_zero","mul_zero","q_equals_width"):cases.append((kind,bits,maximum,False))
  for value in (maximum,-(1<<(bits-1))+1):cases.append(("power2_wrapped",bits,value,False))
 for kind,bits,value,negative in cases:
  case,ir,bindings,expected,active=make(kind,bits,value,negative)
  source,read,_=origins.evaluate(ir,case,bindings)
  np.testing.assert_array_equal(source,expected);assert set(map(int,read))==active
  for enabled in (False,True):
   name=f"{kind}-i{bits}-value{value}-{'negative' if negative else 'nonnegative'}-{'on' if enabled else 'off'}"
   key=(ir,enabled)
   if key not in cache:
    cache[key]=subprocess.run([a.opt,f"--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization={'true' if enabled else 'false'}"],input=ir,text=True,capture_output=True)
   p=cache[key];row=dict(name=name,kind=kind,bits=bits,value=value,negative_mask=negative,composite=enabled,compiler_returncode=p.returncode)
   try:
    assert p.returncode==0,p.stderr
    actual,read,executed=origins.evaluate(p.stdout,case,bindings)
    row.update(actual=np.asarray(actual).tolist(),expected=expected.tolist(),active_addresses=sorted(set(map(int,read))))
    np.testing.assert_array_equal(actual,expected);assert set(map(int,read))==active
    row.update(ok=True,status="guarded" if "tts.composite_fallback" in p.stdout else "full" if t.pointer_is_structured(p.stdout) else "fallback",executed_fallback=any(e["fallback"] for e in executed))
   except Exception as e:row.update(ok=False,status="error",error=str(e))
   for label,data in [("input.mlir",ir),("output.mlir",p.stdout),("stderr.txt",p.stderr),("bindings.json",json.dumps(bindings,indent=2))]:(out/f"{name}.{label}").write_text(data)
   rows.append(row)
 binary=Path(a.opt)
 summary=dict(compiler_sha256=hashlib.file_digest(binary.open("rb"),"sha256").hexdigest(),count=len(rows),compilations=len(cache),errors=sum(not r["ok"] for r in rows),summary={s:sum(r["status"]==s for r in rows) for s in ("full","guarded","fallback","error")})
 (out/"report.json").write_text(json.dumps(rows,indent=2));(out/"manifest.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
 for row in rows:
  if not row["ok"]:print(row["name"]+": "+row["error"].strip().split("\n")[0])
 return int(any(not r["ok"] for r in rows))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--opt",required=True);p.add_argument("--out",required=True);sys.exit(main(p.parse_args()))

