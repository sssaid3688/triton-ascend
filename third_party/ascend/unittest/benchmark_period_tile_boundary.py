"""Three boundary probes: 3 warmups, 3 samples, one round per compiler."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-source', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--platform', choices=['a2', 'a3', 'a5'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    resources = Path(__file__).resolve().parent / 'period_tile_boundary'
    variants = {}
    for variant, source in [('old_off', args.old_source), ('old_on', args.old_source),
                            ('candidate_on', args.source)]:
        source = source.resolve()
        native = source / 'python/triton/_C/libtriton.so'
        variants[variant] = dict(source=str(source),
            native_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ['worker.py', 'boundary_kernels.py']:
        shutil.copyfile(resources / name, out / name)
    cases = json.loads((resources / 'cases.json').read_text())
    (out / 'plan.json').write_text(json.dumps(dict(host=args.platform, cases=cases,
                                                variants=variants), indent=2))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TRITON_DISABLE_FFTS='0',
               TRITON_ALL_BLOCKS_PARALLEL='1')
    results = []
    for index in range(len(cases)):
        for variant in variants:
            with (out / f'{index}-{variant}.log').open('w') as log:
                completed = subprocess.run([sys.executable, '-B', str(out / 'worker.py'),
                    str(index), variant], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
            path = out / variant / str(index) / 'result.json'
            row = json.loads(path.read_text()) if path.exists() else dict(
                index=index, variant=variant, status='worker_failed', exit=completed.returncode)
            results.append(row)
            (out / 'results.json').write_text(json.dumps(results, indent=2))
            print(json.dumps({k: row.get(k) for k in ['index', 'variant', 'status',
                'latency_median_us', 'numeric_ok', 'guard_ok', 'exact_vs_old_off']}), flush=True)
            if completed.returncode or row['status'] != 'ok':
                raise SystemExit(1)


if __name__ == '__main__':
    main()
