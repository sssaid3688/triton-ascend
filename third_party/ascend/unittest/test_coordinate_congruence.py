# Exact compile-time congruence proof controls, including negative wrapped origins.
import argparse,json,hashlib,subprocess
from pathlib import Path
import numpy as np
import test_composite_linearization as t
from test_segmented_linearization import Case

def make(block,factor,bits):
    ty=f'tensor<{block}xi{bits}>';fp=f'tensor<{block}xf32>';pt=f'tensor<{block}x!tt.ptr<f32>>'
    lines=[f'module {{ tt.func public @test(%p: !tt.ptr<f32>) -> {fp} {{',f'%pid = tt.get_program_id x : i32',f'%factor = arith.constant {factor} : i32','%offset32 = arith.muli %pid, %factor : i32',f'%r32 = tt.make_range {{start = 0 : i32, end = {block} : i32}} : tensor<{block}xi32>']
    offset='%offset32';lane='%r32'
    if bits==64:lines += ['%offset64 = arith.extsi %offset32 : i32 to i64',f'%r64 = arith.extsi %r32 : tensor<{block}xi32> to {ty}'];offset='%offset64';lane='%r64'
    lines += [f'%s = tt.splat {offset} : i{bits} -> {ty}',f'%x = arith.addi %s, {lane} : {ty}',f'%d = arith.constant dense<128> : {ty}',f'%address = arith.remsi {lane}, %d : {ty}',f'%limit = arith.constant dense<1024> : {ty}',f'%half = arith.constant dense<64> : {ty}',f'%global = arith.cmpi slt, %x, %limit : {ty}',f'%local = arith.cmpi slt, %address, %half : {ty}',f'%mask = arith.andi %global, %local : tensor<{block}xi1>',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, %address : {pt}, {ty}',f'%zero = arith.constant dense<0.0> : {fp}',f'%v = tt.load %ptr, %mask, %zero : {pt}',f'tt.return %v : {fp}','} }']
    return '\n'.join(lines)
def wrap(n,b):return (int(n)+(1<<(b-1)))%(1<<b)-(1<<(b-1))
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for block in [128,256,512]:
      for factor in [0,128,256,512]:
       for bits in [32,64]:
        ir=make(block,factor,bits);p=subprocess.run([a.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
        name=f'b{block}-f{factor}-i{bits}'
        for pid in [0,1,3,4,8388607,8388608,16777215,16777216,2147483647]:
          row=dict(name=name,pid=pid)
          try:
            assert p.returncode==0,p.stderr
            c=Case(block=block,bits=bits,program_id=pid)
            actual,read=t.numerical_eval(p.stdout,c)
            origin=wrap(pid*factor,32);x=np.array([wrap(origin+i,bits) for i in range(block)],dtype=np.int64);address=np.arange(block)%128;valid=(x<1024)&(address<64);expected=np.where(valid,t.MEMORY[address],0.)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=0);assert set(map(int,read))==set(map(int,address[valid]))
            if block<=factor or factor==0 or bits==64:assert 'tts.composite_fallback' not in p.stdout,'statically safe power-of-two alignment still guarded'
            row.update(ok=True,guarded='tts.composite_fallback' in p.stdout)
          except Exception as e:row.update(ok=False,error=str(e))
          rows.append(row)
        (out/(name+'.input.mlir')).write_text(ir);(out/(name+'.output.mlir')).write_text(p.stdout)
    (out/'report.json').write_text(json.dumps(rows,indent=2));(out/'manifest.json').write_text(json.dumps(dict(binary_sha256=hashlib.sha256(Path(a.opt).read_bytes()).hexdigest()),indent=2));print(dict(total=len(rows),passed=sum(r['ok'] for r in rows)));return int(any(not r['ok'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);raise SystemExit(main(p.parse_args()))
