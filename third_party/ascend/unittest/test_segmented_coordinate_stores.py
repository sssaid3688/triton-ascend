# Independent store-memory checks for original-width segmented guards.
import argparse, hashlib, json, random, re, subprocess, sys
from pathlib import Path
import numpy as np
import test_composite_linearization as t
from test_segmented_linearization import Case
source=re.sub(r'    env=\{.*?\}\n    addresses=', '    env=dict(BINDINGS)\n    addresses=',t.evaluator_source,count=1,flags=re.S)
source=source.replace('        if line.startswith("tt.return"):', '        if line.startswith("tt.return") and not SSA.findall(line):\n            return OUTPUT, np.concatenate(addresses) if addresses else np.array([],dtype=int)\n        if line.startswith("tt.return"):')
source=source.replace('        match=re.match(','''        if line.startswith("tt.store"):
            references=SSA.findall(line); values=[env[r] for r in references if r in env]
            indices=np.asarray(values[0],dtype=np.int64)
            mask=np.broadcast_to(values[2],indices.shape).astype(bool) if len(values)>2 else np.ones(indices.shape,dtype=bool)
            active=indices[mask]
            if np.any(active<0) or np.any(active>=len(OUTPUT)): raise AssertionError("store out of allocated range")
            OUTPUT[active]=np.broadcast_to(values[1],indices.shape)[mask]
            addresses.append(active.reshape(-1)); EXECUTED.append(dict(fallback="tts.composite_fallback" in line,count=int(active.size)))
            continue
        match=re.match(''',1)
scope=dict(t.reference.__dict__);exec(source,scope)
def wrap(n,bits):return (int(n)+(1<<(bits-1)))%(1<<bits)-(1<<(bits-1))
def make(rng,i):
    b=rng.choice([8,16,32,64,128,256]);bits=rng.choice([32,64]);d=rng.choice([3,5,7,16,31,63,65,129]);pitch=d+rng.choice([1,3,7])
    kind=['positive','negative','tile_overflow'][i%3]
    origin=rng.randrange(1000) if kind=='positive' else -rng.randrange(1,b+1) if kind=='negative' else (1<<(bits-1))-1-rng.randrange(b)
    low=rng.randrange(b//2);hi=rng.choice([low,low+1,b,b-1]);lower=max(0,origin)+low if kind=='positive' else 0;upper=max(0,origin)+hi if kind=='positive' else b
    ty=f'tensor<{b}xi{bits}>';fp=f'tensor<{b}xf32>';bt=f'tensor<{b}xi1>';pt=f'tensor<{b}x!tt.ptr<f32>>'
    lines=[f'module {{ tt.func public @test(%p: !tt.ptr<f32>, %origin: i{bits}, %lower: i{bits}, %upper: i{bits}) {{',f'%r32 = tt.make_range {{start = 0 : i32, end = {b} : i32}} : tensor<{b}xi32>']
    lane='%r32'
    if bits==64:lines.append(f'%r = arith.extsi %r32 : tensor<{b}xi32> to {ty}');lane='%r'
    lines += [f'%s = tt.splat %origin : i{bits} -> {ty}',f'%x = arith.addi {lane}, %s : {ty}',f'%d = arith.constant dense<{d}> : {ty}',f'%pitch = arith.constant dense<{pitch}> : {ty}',f'%q = arith.divsi %x, %d : {ty}',f'%rem = arith.remsi %x, %d : {ty}',f'%row = arith.muli %q, %pitch : {ty}',f'%offset = arith.addi %row, %rem : {ty}',f'%lo = tt.splat %lower : i{bits} -> {ty}',f'%hi = tt.splat %upper : i{bits} -> {ty}',f'%m0 = arith.cmpi sge, %x, %lo : {ty}',f'%m1 = arith.cmpi slt, %x, %hi : {ty}',f'%mask = arith.andi %m0, %m1 : {bt}',f'%values = arith.sitofp {lane} : {ty} to {fp}',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, %offset : {pt}, {ty}',f'tt.store %ptr, %values, %mask : {pt}','tt.return','} }']
    bindings=dict(zip(['%p','%origin','%lower','%upper'],[0,origin,lower,upper]));bindings.update({f'%arg{i}':v for i,v in enumerate([0,origin,lower,upper])})
    expected=np.full(len(t.MEMORY),-12345.);addresses=[]
    for lane in range(b):
        x=wrap(origin+lane,bits)
        if lower<=x<upper:
            address=(x//d)*pitch+x%d;expected[address]=lane;addresses.append(address)
    return Case(block=b,bits=bits),kind,'\n'.join(lines),bindings,expected,set(addresses)
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[];rng=random.Random(2026112602)
    for i in range(a.count):
      case,kind,ir,bindings,expected,addresses=make(rng,i);row=dict(index=i,kind=kind,bits=case.bits,block=case.block)
      run=subprocess.run([a.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-mask-fallback-conversion=false enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
      try:
        assert run.returncode==0,run.stderr
        for program in [ir,run.stdout]:
          scope['BINDINGS']=bindings;scope['OUTPUT']=np.full(len(t.MEMORY),-12345.);scope['EXECUTED']=[]
          actual,read=scope['numerical_eval'](program,case)
          np.testing.assert_array_equal(actual,expected);assert set(map(int,read))==addresses
        status='guarded' if 'tts.composite_fallback' in run.stdout else 'full' if 'tts.segmented' in run.stdout else 'fallback'
        row.update(ok=True,status=status,executed_fallback=any(x['fallback'] for x in scope['EXECUTED']))
        if kind=='positive':assert status!='fallback' and not row['executed_fallback'],'positive origin failed candidate'
      except Exception as e:row.update(ok=False,error=str(e))
      if not row['ok'] or i<3:
        (out/f'{i}.input.mlir').write_text(ir);(out/f'{i}.output.mlir').write_text(run.stdout);(out/f'{i}.bindings.json').write_text(json.dumps(bindings))
      rows.append(row)
    (out/'protocol.py').write_text(Path(__file__).read_text());(out/'report.json').write_text(json.dumps(rows,indent=2));(out/'manifest.json').write_text(json.dumps(dict(binary_sha256=hashlib.sha256(Path(a.opt).read_bytes()).hexdigest(),seed=2026112602),indent=2))
    print({kind:{'passed':sum(x['kind']==kind and x['ok'] for x in rows),'count':sum(x['kind']==kind for x in rows)} for kind in ['positive','negative','tile_overflow']});return int(any(not x['ok'] for x in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=300);sys.exit(main(p.parse_args()))
