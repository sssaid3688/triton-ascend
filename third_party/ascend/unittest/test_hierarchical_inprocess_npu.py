"""Run the existing algebraic device manifest in one initialized process.

Each case retains its input manifest, IR, exact numerical/guard checks and
compiler identity. Stop at the first failure; never reuse a failed context.
This is correctness validation, not a performance measurement.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace
import test_hierarchical_npu as tests
from composite_test_resources import wait_exclusive


def main(args):
    out=Path(args.out).resolve()
    if tests.WORKSPACE not in out.parents:
        raise ValueError('Output must remain in the workspace')
    out.mkdir(parents=True,exist_ok=True)
    if any((out/name).exists() for name in ('manifest.json','report.json')):
        raise ValueError('Use a fresh output directory; previous results must remain separate')
    manifest=tests.cases()
    if args.only:
        unknown=set(args.only)-{c['id'] for c in manifest}
        if unknown:raise ValueError(f'Unknown case IDs: {sorted(unknown)}')
        manifest=[c for c in manifest if c['id'] in args.only]
    if not manifest:raise ValueError('No cases selected')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    native=tests.native_path();frozen=tests.sha(native)
    wrapper_sha=tests.sha(__file__);kernel_sha=tests.sha(tests.__file__)
    os.environ['ASCEND_RT_VISIBLE_DEVICES']=str(args.device)
    wait_exclusive('hierarchical_final_correctness',out)
    # One cache/context avoids repeatedly building the driver support module.
    # All entries still carry the complete specialization and option key.
    for key,folder in [('TRITON_CACHE_DIR','cache'),('TRITON_DUMP_DIR','dump'),
                       ('TMPDIR','tmp'),('ASCEND_CACHE_PATH','ascend-cache'),
                       ('ASCEND_WORK_PATH','ascend-work'),('ASCEND_PROCESS_LOG_PATH','ascend-log')]:
        path=out/folder;path.mkdir(exist_ok=True);os.environ[key]=str(path)
    versions=['false','true'] if args.enabled=='both' else [args.enabled]
    rows=[]
    for case in manifest:
        for version in versions:
            folder=out/case['id']/version;folder.mkdir(parents=True,exist_ok=True)
            path=folder/'case.json';path.write_text(json.dumps(case,indent=2))
            started=time.time()
            try:
                if tests.sha(native)!=frozen:raise RuntimeError('Compiler changed')
                if tests.sha(__file__)!=wrapper_sha or tests.sha(tests.__file__)!=kernel_sha:
                    raise RuntimeError('Validation script changed during the suite')
                code=tests.worker(SimpleNamespace(out=str(folder),case=str(path),enabled=version))
                row=json.loads((folder/'result.json').read_text())
                assert row['case']==case and row['enabled']==(version=='true'),'worker result identity mismatch'
                artifacts={}
                for stage in ('ttir','ttadapter','bcmlir'):
                    artifact=folder/(stage+'.mlir')
                    if artifact.is_file():
                        artifacts[stage]=dict(path=str(artifact),sha256=tests.sha(artifact))
                if row.get('ok'):
                    assert 'ttir' in artifacts and 'ttadapter' in artifacts,'successful case lacks required IR'
                row['ir_artifacts']=artifacts
            except Exception:
                code=1
                row=dict(case=case,enabled=version=='true',ok=False,numerical_ok=False,
                         error=traceback.format_exc())
                (folder/'wrapper-error.json').write_text(json.dumps(row,indent=2))
            row['case_manifest_sha256']=tests.sha(path)
            row.update(artifact_dir=str(folder),exit_code=code,elapsed_s=time.time()-started)
            unchanged=tests.sha(native)==frozen
            scripts_unchanged=tests.sha(__file__)==wrapper_sha and tests.sha(tests.__file__)==kernel_sha
            row['frozen_compiler_identity_valid']=unchanged
            row['validation_scripts_unchanged']=scripts_unchanged
            if code or not unchanged or not scripts_unchanged:row['ok']=False
            rows.append(row)
            report=dict(native_sha256_before=frozen,native_sha256_after=tests.sha(native),
                script_sha256=wrapper_sha,kernel_script_sha256=kernel_sha,
                manifest_sha256=tests.sha(out/'manifest.json'),
                execution='Single initialized process; immediate stop on any error; not timing data.',
                cases_planned=len(manifest)*len(versions),cases_completed=len(rows),
                failures=sum(not r['ok'] for r in rows),compiler_unchanged=unchanged,
                conversion_counts=dict(collections.Counter(r.get('conversion',{}).get('status','error') for r in rows)),rows=rows)
            (out/'report.json').write_text(json.dumps(report,indent=2))
            print('CASE_COMPLETE',case['id'],version,row['ok'],flush=True)
            if code or not row['ok'] or not unchanged or not scripts_unchanged:return 1
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--enabled',choices=['both','true','false'],default='both')
    parser.add_argument('--device',type=int,default=1)
    parser.add_argument('--only',nargs='+')
    raise SystemExit(main(parser.parse_args()))
