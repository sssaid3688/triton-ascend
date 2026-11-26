"""Independent address/value checks for composite address linearization.

This suite counts guarded conversions separately from full conversions; an
unchanged successful compiler exit is never counted as new coverage.
"""
from pathlib import Path
import argparse, importlib.util, inspect, json, random, subprocess, sys
import numpy as np

ROOT=Path('/home/oyhj/triton_cann')
UNIT=Path(__file__).resolve().parent
if not (UNIT/'test_segmented_linearization.py').exists():
    UNIT=ROOT/'src/triton-ascend/third_party/ascend/unittest'
sys.path.insert(0,str(UNIT))
from test_segmented_linearization import Case, MEMORY, numerical_eval, pointer_is_structured
import re
# Add rank-reduced slice insertion to the reference IR interpreter. The source
# evaluator predates multidimensional tests; NumPy requires the unit dimensions
# to be made explicit, whereas MLIR permits their omission.
import test_segmented_linearization as reference
evaluator_source=inspect.getsource(reference.numerical_eval).replace(
    'out[slice_args(rest,env)]=vals[0]',
    'view=out[slice_args(rest,env)]; view[...] = np.asarray(vals[0]).reshape(view.shape)')
evaluator_source=evaluator_source.replace('env[name]=np.asarray(vals[0])[slice_args(rest,env)]',
    'part=np.asarray(vals[0])[slice_args(rest,env)]; env[name]=part.reshape(shape) if shape and -1 not in shape else part.squeeze() if part.ndim>len(shape) else part')
def exact_div(a,b):
    a,b=np.broadcast_arrays(np.asarray(a,dtype=object),np.asarray(b,dtype=object))
    value=np.frompyfunc(lambda x,y:(abs(int(x))//abs(int(y)))*(1 if (x>=0)==(y>=0) else -1),2,1)(a,b)
    return np.asarray(value,dtype=np.int64)
reference.exact_div=exact_div
def wrap_integer(value,bits):
    # Keep scalar arithmetic in Python integers. NumPy's 0-D object/large-int
    # promotion can otherwise round small i64 values through a floating scalar.
    half=1 << (bits-1);modulus=1 << bits
    return np.asarray(np.frompyfunc(lambda x:(int(x)+half)%modulus-half,1,1)(
        np.asarray(value,dtype=object)),dtype=np.int64)
reference.wrap_integer=wrap_integer
evaluator_source=evaluator_source.replace('np.trunc(np.asarray(vals[0])/vals[1]).astype(np.int64)','exact_div(vals[0],vals[1])')
evaluator_source=evaluator_source.replace('        elif op=="tt.broadcast": env[name]=np.broadcast_to(vals[0],shape)',
    '        elif op=="tt.broadcast": env[name]=np.broadcast_to(vals[0],shape)\n        elif op=="tt.trans": env[name]=np.transpose(vals[0],tuple(int(x) for x in re.search(r"order\\s*=\\s*array<i32:\\s*([^>]+)>",rest).group(1).split(",")))')
evaluator_source=evaluator_source.replace('        else: raise NotImplementedError(op)',
    '''        else: raise NotImplementedError(op)
        if op in ("arith.constant","arith.addi","arith.subi","arith.muli","arith.extsi","arith.extui","arith.trunci","arith.index_cast","tt.splat"):
            result_type=rest.split(" to ")[-1] if " to " in rest else rest.split(":")[-1]
            widths=re.findall(r"(?:x|^|\\s)i(32|64)(?:>|$|\\s)",result_type.strip())
            if widths:
                env[name]=wrap_integer(env[name],int(widths[-1]))''')
exec(evaluator_source,reference.__dict__)
numerical_eval=reference.numerical_eval
structure_source=inspect.getsource(reference.pointer_is_structured).replace(
    '(?:div|rem)[su]i','(?:(?:div|rem)[su]i|minsi|maxsi|select)')
exec(structure_source,reference.__dict__)
pointer_is_structured=reference.pointer_is_structured

def clamp_case(rng,index):
    b=rng.choice([16,32,64,128]);d=rng.choice([1,3,5,7,16,30,65,129])
    shift=rng.randrange(0,80);count=rng.randrange(b+1)
    lower=rng.randrange(0,8);upper=lower+rng.randrange(0,8)
    c=Case(block=b,divisor=d,shift=shift,operation='div',mask='linear',
           valid_count=count,other=rng.choice(['scalar','nan','tensor']),
           bits=rng.choice([32,64]),dynamic_shift=index%3==0)
    ir=c.mlir();t=f'tensor<{b}xi{c.bits}>'
    ir=ir.replace('%ptr = tt.addptr',f'%clo = arith.constant dense<{lower}> : {t}\n%chi = arith.constant dense<{upper}> : {t}\n%clamped_lo = arith.maxsi %div, %clo : {t}\n%clamped = arith.minsi %clamped_lo, %chi : {t}\n%ptr = tt.addptr')
    ir=ir.replace('%ps, %div :','%ps, %clamped :')
    x=shift+np.arange(b);address=np.clip(x//d,lower,upper);mask=np.arange(b)<count
    other=(-17+np.arange(b)*.25) if c.other=='tensor' else np.full(b,np.nan if c.other=='nan' else -17.)
    expected=np.where(mask,MEMORY[address],other)
    return c,ir,expected,address[mask]

def radix_case(rng,index):
    f=rng.choice([2,4,8,16]);p=rng.choice([3,5,7,12]);q=rng.choice([3,5,7,129])
    rows=rng.choice([p-1,p,p+1,2*p+1]);b=f*rows
    shift=f*rng.randrange(0,3*p*q);count=f*rng.randrange(rows+1)
    dynamic=index%2==0
    c=Case(block=b,shift=shift,valid_count=count,program_shift=dynamic,program_id=rng.choice([0,1,3]))
    effective=c.effective_shift
    t=f'tensor<{b}xi32>';fp=f'tensor<{b}xf32>'
    head=f'module {{ tt.func public @test(%p: !tt.ptr<f32>, %length: i32) -> {fp} {{'
    lines=[head]
    if dynamic:
        lines += ['%pid = tt.get_program_id x : i32',f'%block = arith.constant {b} : i32',f'%start = arith.constant {shift} : i32','%origin = arith.muli %pid, %block : i32','%shift = arith.addi %origin, %start : i32']
    else: lines += [f'%shift = arith.constant {shift} : i32']
    for name,n in [('f',f),('p',p),('q',q),('fp',f*p),('fq',f*q),('fpq',f*p*q),('limit',effective+count)]:
        lines += [f'%{name} = arith.constant dense<{n}> : {t}']
    lines += [f'%r = tt.make_range {{start = 0 : i32, end = {b} : i32}} : {t}',f'%s = tt.splat %shift : i32 -> {t}',f'%x = arith.addi %s, %r : {t}',
       f'%lo = arith.remsi %x, %f : {t}',f'%a = arith.divsi %x, %f : {t}',f'%mid = arith.remsi %a, %p : {t}',f'%aa = arith.divsi %x, %fp : {t}',f'%hi = arith.remsi %aa, %q : {t}',f'%top = arith.divsi %x, %fpq : {t}',
       f'%a0 = arith.muli %hi, %f : {t}',f'%a1 = arith.muli %mid, %fq : {t}',f'%a2 = arith.muli %top, %fpq : {t}',f'%a3 = arith.addi %lo, %a0 : {t}',f'%a4 = arith.addi %a1, %a2 : {t}',f'%offset = arith.addi %a3, %a4 : {t}',f'%mask = arith.cmpi slt, %x, %limit : {t}',f'%ps = tt.splat %p : !tt.ptr<f32> -> tensor<{b}x!tt.ptr<f32>>',f'%ptr = tt.addptr %ps, %offset : tensor<{b}x!tt.ptr<f32>>, {t}',f'%other = arith.constant dense<-17.0> : {fp}',f'%value = tt.load %ptr, %mask, %other : tensor<{b}x!tt.ptr<f32>>',f'tt.return %value : {fp}','} }']
    # The function's pointer parameter and a radix constant must have distinct SSA names.
    ir='\n'.join(lines).replace('%p = arith.constant','%period = arith.constant').replace('%a, %p :','%a, %period :')
    x=effective+np.arange(b);idx=x%f+f*((x//(f*p))%q)+f*q*((x//f)%p)+f*p*q*(x//(f*p*q))
    mask=np.arange(b)<count
    return c,ir,np.where(mask,MEMORY[idx],-17.),idx[mask]

def mask_case(rng,index):
    p=rng.choice([2,4,8,16]);rep=rng.choice([2,3,4]);x=p*rep;y=rng.choice([2,4,8])
    nx=rng.randrange(x+1);ny=rng.randrange(y+1);pitch=y+3
    c=Case(block=x,shift=0,valid_count=nx)
    xt=f'tensor<{x}x1xi32>';yt=f'tensor<1x{y}xi32>';t=f'tensor<{x}x{y}xi32>';bt=f'tensor<{x}x{y}xi1>';ft=f'tensor<{x}x{y}xf32>';pt=f'tensor<{x}x{y}x!tt.ptr<f32>>'
    lines=[f'module {{ tt.func public @test(%p: !tt.ptr<f32>, %length: i32) -> {ft} {{',
      f'%rx = tt.make_range {{start = 0 : i32, end = {x} : i32}} : tensor<{x}xi32>',f'%ry = tt.make_range {{start = 0 : i32, end = {y} : i32}} : tensor<{y}xi32>',f'%x = tt.expand_dims %rx {{axis = 1 : i32}} : tensor<{x}xi32> -> {xt}',f'%y = tt.expand_dims %ry {{axis = 0 : i32}} : tensor<{y}xi32> -> {yt}',f'%d = arith.constant dense<{p}> : {xt}',f'%pitch = arith.constant dense<{pitch}> : {xt}',f'%nx = arith.constant dense<{nx}> : {xt}',f'%ny = arith.constant dense<{ny}> : {yt}',
      f'%rem = arith.remsi %x, %d : {xt}',f'%row = arith.muli %rem, %pitch : {xt}',f'%xx = tt.broadcast %row : {xt} -> {t}',f'%yy = tt.broadcast %y : {yt} -> {t}',f'%offset = arith.addi %xx, %yy : {t}',f'%mx = arith.cmpi slt, %x, %nx : {xt}',f'%my = arith.cmpi slt, %y, %ny : {yt}',f'%mxx = tt.broadcast %mx : tensor<{x}x1xi1> -> {bt}',f'%myy = tt.broadcast %my : tensor<1x{y}xi1> -> {bt}',f'%mask = arith.andi %mxx, %myy : {bt}',f'%ps = tt.splat %p : !tt.ptr<f32> -> {pt}',f'%ptr = tt.addptr %ps, %offset : {pt}, {t}',f'%other = arith.constant dense<-17.0> : {ft}',f'%value = tt.load %ptr, %mask, %other : {pt}',f'tt.return %value : {ft}','} }']
    idx=np.arange(x)[:,None]%p*pitch+np.arange(y)[None,:]
    mask=(np.arange(x)[:,None]<nx)&(np.arange(y)[None,:]<ny)
    ir='\n'.join(lines)
    if index%2:
        lx=rng.randrange(nx+1);ly=rng.randrange(ny+1)
        ir=ir.replace('%ps = tt.splat',f'%lx = arith.constant dense<{lx}> : {xt}\n%ly = arith.constant dense<{ly}> : {yt}\n%mlx = arith.cmpi sge, %x, %lx : {xt}\n%mly = arith.cmpi sge, %y, %ly : {yt}\n%mlxx = tt.broadcast %mlx : tensor<{x}x1xi1> -> {bt}\n%mlyy = tt.broadcast %mly : tensor<1x{y}xi1> -> {bt}\n%ml = arith.andi %mlxx, %mlyy : {bt}\n%bounded = arith.andi %mask, %ml : {bt}\n%ps = tt.splat').replace('%ptr, %mask, %other','%ptr, %bounded, %other')
        mask&=(np.arange(x)[:,None]>=lx)&(np.arange(y)[None,:]>=ly)
    other=np.full((x,y),-17.)
    if index%3==1:
        ir=ir.replace('dense<-17.0>','dense<0x7FC00000>');other[:]=np.nan
    elif index%3==2:
        old=f'%other = arith.constant dense<-17.0> : {ft}'
        ir=ir.replace(old,f'%other_x = arith.sitofp %x : {xt} to tensor<{x}x1xf32>\n%other_b = tt.broadcast %other_x : tensor<{x}x1xf32> -> {ft}\n%other_base = arith.constant dense<-17.0> : {ft}\n%other = arith.addf %other_b, %other_base : {ft}')
        other=np.broadcast_to(np.arange(x)[:,None]-17.,(x,y))
    return c,ir,np.where(mask,MEMORY[idx],other),idx[mask]

def mask3_case(rng,index):
    c,ir,expected,addresses=mask_case(rng,index)
    x,y=expected.shape;pitch=(x+1)*(y+3)
    pt=f'tensor<{x}x{y}x!tt.ptr<f32>>';pt3=f'tensor<2x{x}x{y}x!tt.ptr<f32>>';ft=f'tensor<{x}x{y}xf32>';ft3=f'tensor<2x{x}x{y}xf32>';bt=f'tensor<{x}x{y}xi1>';bt3=f'tensor<2x{x}x{y}xi1>'
    mask='%bounded' if index%2 else '%mask'
    lines=[f'%pe = tt.expand_dims %ptr {{axis = 0 : i32}} : {pt} -> tensor<1x{x}x{y}x!tt.ptr<f32>>',f'%pb = tt.broadcast %pe : tensor<1x{x}x{y}x!tt.ptr<f32>> -> {pt3}',
      '%zr = tt.make_range {start = 0 : i32, end = 2 : i32} : tensor<2xi32>',f'%zp = arith.constant dense<{pitch}> : tensor<2xi32>','%zs = arith.muli %zr, %zp : tensor<2xi32>','%ze = tt.expand_dims %zs {axis = 1 : i32} : tensor<2xi32> -> tensor<2x1xi32>','%zee = tt.expand_dims %ze {axis = 2 : i32} : tensor<2x1xi32> -> tensor<2x1x1xi32>',f'%zb = tt.broadcast %zee : tensor<2x1x1xi32> -> tensor<2x{x}x{y}xi32>',f'%p3 = tt.addptr %pb, %zb : {pt3}, tensor<2x{x}x{y}xi32>',f'%me = tt.expand_dims {mask} {{axis = 0 : i32}} : {bt} -> tensor<1x{x}x{y}xi1>',f'%m3 = tt.broadcast %me : tensor<1x{x}x{y}xi1> -> {bt3}',f'%oe = tt.expand_dims %other {{axis = 0 : i32}} : {ft} -> tensor<1x{x}x{y}xf32>',f'%o3 = tt.broadcast %oe : tensor<1x{x}x{y}xf32> -> {ft3}',f'%value = tt.load %p3, %m3, %o3 : {pt3}']
    ir=ir.replace(f'%value = tt.load %ptr, {mask}, %other : {pt}','\n'.join(lines)).replace(f') -> {ft} {{',f') -> {ft3} {{').replace(f'tt.return %value : {ft}',f'tt.return %value : {ft3}')
    # Evaluate the original IR independently for the third-dimensional offset.
    original,read=numerical_eval(ir,c)
    return c,ir,original,read

def radix_tail_case(rng,index):
    c,ir,_,_=radix_case(rng,index)
    # Replace the upper bound by the real scalar argument, without an assumed
    # multiple_of annotation. Include a nonaligned lower bound in half the tests.
    ir=re.sub(r'%limit = arith.constant dense<\d+> : (tensor<[^>]+>)',r'%limit = tt.splat %length : i32 -> \1',ir)
    count=rng.randrange(c.block+1)
    from dataclasses import replace
    c=replace(c,valid_count=count)
    if index%2:
        lower=c.effective_shift+rng.randrange(count+1)
        t=f'tensor<{c.block}xi32>';mt=f'tensor<{c.block}xi1>'
        ir=ir.replace('%ps = tt.splat',f'%lower = arith.constant dense<{lower}> : {t}\n%lm = arith.cmpi sge, %x, %lower : {t}\n%bounded = arith.andi %mask, %lm : {mt}\n%ps = tt.splat').replace('%ptr, %mask, %other','%ptr, %bounded, %other')
    expected,addresses=numerical_eval(ir,c)
    return c,ir,expected,addresses

def transpose_case(rng,index):
    c,ir,expected,addresses=mask_case(rng,index)
    x,y=expected.shape;ft=f'tensor<{x}x{y}xf32>';ftt=f'tensor<{y}x{x}xf32>';pt=f'tensor<{x}x{y}x!tt.ptr<f32>>';ptt=f'tensor<{y}x{x}x!tt.ptr<f32>>';bt=f'tensor<{x}x{y}xi1>';btt=f'tensor<{y}x{x}xi1>'
    mask='%bounded' if index%2 else '%mask'
    new=f'%pt = tt.trans %ptr {{order = array<i32: 1, 0>}} : {pt} -> {ptt}\n%mt = tt.trans {mask} {{order = array<i32: 1, 0>}} : {bt} -> {btt}\n%ot = tt.trans %other {{order = array<i32: 1, 0>}} : {ft} -> {ftt}\n%value = tt.load %pt, %mt, %ot : {ptt}'
    ir=ir.replace(f'%value = tt.load %ptr, {mask}, %other : {pt}',new).replace(f') -> {ft} {{',f') -> {ftt} {{').replace(f'tt.return %value : {ft}',f'tt.return %value : {ftt}')
    return c,ir,expected.T,addresses

def run(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(594);records=[]
    for category,generator in [('clamp',clamp_case),('radix',radix_case),('mask',mask_case),('mask3',mask3_case),('radix_tail',radix_tail_case),('transpose',transpose_case)]:
        for index in range(args.count):
            c,ir,expected,addresses=generator(rng,index)
            name=f'{category}_{index:04}'
            proc=subprocess.run([args.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-composite-index-linearization=true'],input=ir,text=True,capture_output=True)
            item=dict(name=name,category=category,returncode=proc.returncode)
            if args.compare:
                baseline=subprocess.run([args.opt,'--triton-to-structured=optimize-dynamic-offset=true enable-composite-index-linearization=false'],input=ir,text=True,capture_output=True)
                item['baseline_status']='compile_error' if baseline.returncode else 'full' if pointer_is_structured(baseline.stdout) else 'fallback'
                if not baseline.returncode:
                    try:
                        original,original_read=numerical_eval(baseline.stdout,c)
                        np.testing.assert_allclose(original,expected,rtol=0,atol=0,equal_nan=True)
                        assert set(original_read.tolist())==set(addresses.tolist())
                        item['baseline_numerical_ok']=True
                    except Exception as error:
                        item['baseline_numerical_ok']=False;item['baseline_error']=str(error)
            try:
                assert proc.returncode==0,proc.stderr
                result,read=numerical_eval(proc.stdout,c)
                np.testing.assert_allclose(result,expected,rtol=0,atol=0,equal_nan=True)
                assert set(read.tolist())==set(addresses.tolist()),'active address set changed'
                item['status']='guarded' if 'tts.composite_fallback' in proc.stdout else 'full' if pointer_is_structured(proc.stdout) else 'fallback'
                item['new_path']='tts.composite' in proc.stdout or 'tts.segmented' in proc.stdout
            except Exception as error:
                item['status']='error';item['error']=str(error)
            if item['status'] in ('error','fallback') or index<4:
                (out/f'{name}.mlir').write_text(ir);(out/f'{name}.result.mlir').write_text(proc.stdout);(out/f'{name}.stderr').write_text(proc.stderr)
            records.append(item)
            if item['status']=='error': print(json.dumps(item),flush=True)
        summary={s:sum(r['status']==s and r['category']==category for r in records) for s in ['full','guarded','fallback','error']}
        print(category,summary,flush=True)
    (out/'report.json').write_text(json.dumps(records,indent=2))
    return int(any(r['status']=='error' for r in records))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opt',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=1000);p.add_argument('--compare',action='store_true')
    sys.exit(run(p.parse_args()))
