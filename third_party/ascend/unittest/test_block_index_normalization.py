"""Check actual native block-index rewriting with an independent APInt oracle.

No NPU initialization or backend compilation is performed. Run against a built
checkout using --python-root <checkout>/python and a new --out directory.
"""
from pathlib import Path
import argparse, hashlib, json, random, re, sys
import numpy as np

def normalized(text):
    return '\n'.join(re.sub(r' loc\([^)]*\)','',x).strip() for x in text.splitlines()
                     if x.strip() and not x.startswith('#loc'))

def evaluate(text,pid,argument):
    values={'%arg':np.asarray(argument,dtype=object),'%arg0':np.asarray(argument,dtype=object)}
    def quotient(a,b):
        assert b!=0
        return (abs(int(a))//abs(int(b)))*(-1 if (a<0)!=(b<0) else 1)
    div=np.vectorize(quotient,otypes=[object])
    for line in normalized(text).splitlines():
        if line.startswith('tt.return'):
            return [values[x] for x in re.findall(r'%[\w]+',line.split(' : ')[0])]
        m=re.match(r'(%\w+) = ([\w.]+) (.*)',line)
        if not m:continue
        name,op,expr=m.groups()
        types=re.findall(r'tensor<(?:\d+x)+i\d+>|(?<![\w])i\d+',expr)
        assert types,(op,expr)
        target=types[-1];bits=int(re.search(r'i(\d+)',target).group(1))
        shape=tuple(map(int,re.findall(r'(\d+)x',target)))
        inputs=[values[x] for x in re.findall(r'%\w+',expr)]
        if op=='arith.constant':
            token=expr.split(' : ')[0]
            if token.startswith('dense<'):token=token[6:-1]
            val=np.asarray(json.loads(token),dtype=object)
            if shape:val=np.broadcast_to(val,shape)
        elif op=='tt.get_program_id':val=np.asarray(pid,dtype=object)
        elif op=='tt.make_range':
            start=int(re.search(r'start = (-?\d+)',expr).group(1))
            end=int(re.search(r'end = (-?\d+)',expr).group(1))
            val=np.arange(start,end,dtype=object)
        elif op in ['tt.splat','tt.broadcast']:val=np.broadcast_to(inputs[0],shape)
        elif op=='tt.expand_dims':
            val=np.expand_dims(inputs[0],int(re.search(r'axis = (\d+)',expr).group(1)))
        elif op in ['arith.extsi','arith.index_cast','arith.trunci']:val=inputs[0]
        elif op=='arith.addi':val=inputs[0]+inputs[1]
        elif op=='arith.subi':val=inputs[0]-inputs[1]
        elif op=='arith.muli':val=inputs[0]*inputs[1]
        elif op=='arith.divsi':val=div(*inputs)
        elif op=='arith.remsi':val=inputs[0]-div(*inputs)*inputs[1]
        else:raise AssertionError('Unsupported emitted operation '+op)
        # APInt semantics at each original operation width, including wrap.
        values[name]=(np.asarray(val,dtype=object)+(1<<(bits-1)))%(1<<bits)-(1<<(bits-1))
    raise AssertionError('No return found')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python-root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.python_root:
        sys.path.insert(0, str(args.python_root.resolve()))
    from triton._C.libtriton import ir, ascend, buffer_ir
    import triton._C.libtriton as native
    if args.python_root:
        expected = args.python_root.resolve() / 'triton/_C/libtriton.so'
        assert Path(native.__file__).resolve() == expected
    args.out.mkdir(parents=True, exist_ok=False)
    ctx = ir.context()
    ir.load_dialects(ctx)
    buffer_ir.load_dialects(ctx)
    ascend.ir.load_dialects(ctx)
    ascend.load_dialects(ctx)
    data = Path(__file__).with_name('block_index_normalization_cases')
    cases = json.loads((data / 'cases.json').read_text())['cases']
    rows = []
    for case in cases:
        path = data / case['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        original = path.read_text()
        bits = case.get('bits', 32)
        maximum = (1 << (bits - 1)) - 1
        lane = (case['n'] - 1) * case.get('stride', 1)
        maxpid = min((maximum - lane - case.get('phase', 0)) // case['step'], (1 << 31) - 1)
        rng = random.Random(594)
        pids = sorted(set([0, 1, 2, 3, 7, 15, 16, 63, 64, 255, 256, maxpid, max(0, maxpid-1)]
                          + [rng.randrange(maxpid+1) for _ in range(15)]))
        parameters = [(pid, 0) for pid in pids]
        if case.get('argument'):
            parameters.extend((0, arg) for arg in [-maximum-1, -65, -1, 1, 63, 64, maximum-lane, maximum])
        outputs = {}
        tested = 0
        for enabled in [False, True]:
            mode = 'on' if enabled else 'off'
            text = None
            current = path
            for iteration in range(2):
                module = ir.parse_mlir_module(str(current), ctx)
                pm = ir.pass_manager(ctx)
                ascend.passes.ttir.add_triton_to_structure(pm, True, enabled, True)
                pm.run(module, 'block_index_normalization_regression')
                emitted = str(module)
                current = args.out / (case['name'] + '.' + mode + ('.twice' if iteration else '') + '.mlir')
                current.write_text(emitted)
                if iteration:
                    assert normalized(text) == normalized(emitted), (case['name'], mode, 'non-idempotent')
                else:
                    text = emitted
            for pid, argument in parameters:
                expected = evaluate(original, pid, argument)
                actual = evaluate(text, pid, argument)
                assert len(expected) == len(actual) == 2
                assert all(np.array_equal(a, b) for a, b in zip(expected, actual)), (case['name'], mode, pid, argument)
                tested += sum(x.size for x in actual)
            outputs[mode] = normalized(text)
        tensor_divrem = sum(bool(re.search(r'arith\.(?:divsi|remsi).* : tensor<', x)) for x in outputs['on'].splitlines())
        if case['expected'] == 'uniform':
            assert tensor_divrem == 0, (case['name'], 'uniform div/rem remains tensor-valued')
        if case['expected'] == 'fallback':
            assert outputs['on'] == outputs['off'], (case['name'], 'unproved expression changed')
        rows.append(dict(name=case['name'], status='pass', compared_integer_elements=tested, tensor_divrem_after=tensor_divrem))
    report = dict(cases=len(rows), compared_integer_elements=sum(x['compared_integer_elements'] for x in rows),
                  native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(), device_test=False, rows=rows)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
