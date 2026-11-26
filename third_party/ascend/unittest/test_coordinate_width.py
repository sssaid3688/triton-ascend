"""CPU-only original-width coordinate overflow regressions.

Compare the emitted program with an independent modular integer reference.
The old segmented path (single rem/div) and new radix path (nested quotient/
remainder) are exercised separately, with composite enabled and disabled.
"""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
import test_composite_linearization as t
import test_composite_origins as origins
from test_segmented_linearization import Case

def wrap(n,bits):
    return (int(n)+(1<<(bits-1)))%(1<<bits)-(1<<(bits-1))
def div(n,d):
    return (abs(int(n))//d)*(1 if n>=0 else -1)

def make(kind,bits,operation,other):
    block=16; narrow=32 if kind=="narrow_ext_wrap" else bits
    maximum=(1<<(narrow-1))-1
    if kind=="narrow_ext_wrap": a=maximum-7;z=1<<31
    elif kind=="double_max_wrap": a=maximum;z=maximum
    elif kind=="tile_overflow_masked": a=maximum-7;z=0
    elif kind=="nowrap": a=13;z=5
    elif kind=="near_max_nowrap": a=maximum-15;z=0
    elif kind=="dynamic_modular_nowrap": a=-(1<<(bits-1));z=-(1<<(bits-1))+7
    else:raise ValueError(kind)
    dynamic=kind=="dynamic_modular_nowrap"
    x=[wrap(wrap(i+a,narrow)+z,bits) for i in range(block)]
    valid=np.array([n>=0 for n in x],dtype=bool)
    masked=kind in ("double_max_wrap","tile_overflow_masked")
    assert masked or valid.all()
    divisor=3 if operation!="div" else 1<<(narrow-2)
    address=[div(n,divisor) if operation=="div" else n-div(n,3)*3 if operation=="rem" else div(n,3)-div(div(n,3),2)*2 for n in x]
    ty=f"tensor<{block}xi{bits}>";nt=f"tensor<{block}xi{narrow}>";fp=f"tensor<{block}xf32>";pt=f"tensor<{block}x!tt.ptr<f32>>"
    args=[("%p","!tt.ptr<f32>",0),("%length","i32",block)]
    if dynamic:args.extend([("%first",f"i{bits}",a),("%second",f"i{bits}",z)])
    ls=["module { tt.func public @test("+", ".join(name+": "+typ for name,typ,_ in args)+f") -> {fp} {{",
        f"%r32 = tt.make_range {{start = 0 : i32, end = {block} : i32}} : tensor<{block}xi32>"]
    lane="%r32"
    if narrow==64:
        ls.append(f"%r = arith.extsi %r32 : tensor<{block}xi32> to {nt}");lane="%r"
    ls.append(f"%a = tt.splat %first : i{bits} -> {nt}" if dynamic else f"%a = arith.constant dense<{a}> : {nt}")
    ls.append(f"%partial = arith.addi {lane}, %a : {nt}")
    partial="%partial"
    if narrow!=bits:ls.append(f"%wide = arith.extsi %partial : {nt} to {ty}");partial="%wide"
    ls.append(f"%z = tt.splat %second : i{bits} -> {ty}" if dynamic else f"%z = arith.constant dense<{z}> : {ty}")
    ls += [f"%x = arith.addi {partial}, %z : {ty}",f"%d = arith.constant dense<{divisor}> : {ty}"]
    if operation=="nested":
        ls += [f"%q = arith.divsi %x, %d : {ty}",f"%two = arith.constant dense<2> : {ty}",f"%offset = arith.remsi %q, %two : {ty}"]
    else:ls.append(f"%offset = arith.{'divsi' if operation=='div' else 'remsi'} %x, %d : {ty}")
    ls += [f"%ps = tt.splat %p : !tt.ptr<f32> -> {pt}",f"%ptr = tt.addptr %ps, %offset : {pt}, {ty}"]
    if masked:
        ls += [f"%zero = arith.constant dense<0> : {ty}",f"%mask = arith.cmpi sge, %x, %zero : {ty}",
               f"%other = arith.constant dense<{'0x7FC00000' if other=='nan' else '-17.0'}> : {fp}",
               f"%v = tt.load %ptr, %mask, %other : {pt}"]
    else:ls.append(f"%v = tt.load %ptr : {pt}")
    ls += [f"tt.return %v : {fp}","} }"]
    expected=np.full(block,np.nan if other=="nan" else -17.)
    active=np.array(address,dtype=np.int64)[valid]
    assert np.all(active>=0) and np.all(active<len(t.MEMORY))
    expected[valid]=t.MEMORY[active]
    bindings={name:value for name,_,value in args};bindings.update({f"%arg{k}":value for k,(_,_,value) in enumerate(args)})
    return Case(block=block,bits=bits),"\n".join(ls),bindings,expected,set(map(int,active))

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    families=[("narrow_ext_wrap",64)]
    families += [(kind,bits) for bits in (32,64) for kind in ("double_max_wrap","tile_overflow_masked","nowrap","near_max_nowrap","dynamic_modular_nowrap")]
    variants=[False,True] if a.composite=="both" else [a.composite=="on"]
    for kind,bits in families:
      for operation in ("rem","div","nested"):
       for other in (("scalar","nan") if kind in ("double_max_wrap","tile_overflow_masked") else ("scalar",)):
        case,ir,bindings,expected,addresses=make(kind,bits,operation,other)
        key=f"{kind}-i{bits}-{operation}-{other}"
        actual,read,_=origins.evaluate(ir,case,bindings)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
        assert set(map(int,read))==addresses
        for enabled in variants:
            name=key+("-on" if enabled else "-off")
            option="true" if enabled else "false"
            p=subprocess.run([a.opt,f"--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization={option}"],input=ir,text=True,capture_output=True)
            row=dict(name=name,kind=kind,bits=bits,operation=operation,other=other,composite=enabled,compiler_returncode=p.returncode)
            try:
                assert p.returncode==0,p.stderr
                actual,read,executed=origins.evaluate(p.stdout,case,bindings)
                row.update(expected=expected.tolist(),actual=np.asarray(actual).tolist(),read=sorted(set(map(int,read))))
                np.testing.assert_allclose(actual,expected,rtol=0,atol=0,equal_nan=True)
                assert set(map(int,read))==addresses,("active address set changed",sorted(addresses),sorted(set(map(int,read))))
                row.update(ok=True,status="guarded" if "tts.composite_fallback" in p.stdout else "full" if t.pointer_is_structured(p.stdout) else "fallback",executed_fallback=any(e["fallback"] for e in executed))
            except Exception as e:row.update(ok=False,status="error",error=str(e))
            for label,data in [("input.mlir",ir),("output.mlir",p.stdout),("stderr.txt",p.stderr),("bindings.json",json.dumps(bindings,indent=2))]:(out/f"{name}.{label}").write_text(data)
            rows.append(row)
    summary={state:sum(r["status"]==state for r in rows) for state in ("full","guarded","fallback","error")}
    binary=Path(a.opt)
    manifest=dict(compiler=str(binary),compiler_sha256=hashlib.file_digest(binary.open("rb"),"sha256").hexdigest(),test_count=len(rows),summary=summary,mode="CPU IR interpreter; no device execution")
    (out/"report.json").write_text(json.dumps(rows,indent=2));(out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    for row in rows:
        if not row["ok"]:print(row["name"]+": "+row["error"].split("\n")[0],flush=True)
    return int(any(not r["ok"] for r in rows))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--opt",required=True);p.add_argument("--out",required=True);p.add_argument("--composite",choices=["on","off","both"],default="both");sys.exit(main(p.parse_args()))

