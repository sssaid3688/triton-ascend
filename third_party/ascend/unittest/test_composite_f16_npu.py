"""FP16 numerical gate reusing the unchanged frozen composite kernels."""
import argparse, hashlib, json
from pathlib import Path
import test_composite_npu as base

def main(a):
    a.dtype='float16';a.benchmark=False;a.graph=False
    code=base.main(a)
    out=Path(a.out);report=out/'report.json'
    if report.exists():
        data=json.loads(report.read_text())
        data.update(dtype='float16',scope='Numerical/source/guard FP16 compatibility check, not performance evidence.',
            wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            unchanged_kernel_script_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest())
        report.write_text(json.dumps(data,indent=2)+'\n')
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--quick',action='store_true')
    raise SystemExit(main(p.parse_args()))
