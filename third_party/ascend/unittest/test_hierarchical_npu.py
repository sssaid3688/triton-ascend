"""Parameterized NPU correctness/coverage gates for hierarchical indices.

Run after activating the triton_cann device environment. Each case executes in
its own process with a bounded timeout. This script measures correctness and
static conversion coverage, not latency. Retained inputs never count as SIMD.
Use --list to inspect the 64-case manifest without importing Torch or Triton.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

WORKSPACE = Path('/home/oyhj/triton_cann')
FAMILIES = ['quotient_mod', 'dropped_digit', 'periodic_gather',
            'permutation', 'reverse_digit', 'quotient']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_path():
    return Path(importlib.util.find_spec('triton._C.libtriton').origin)


def cases():
    result = []
    divisors = [3, 7, 31, 63, 65, 129, 16, 4096]
    for family_index, family in enumerate(FAMILIES):
        for j, divisor in enumerate(divisors):
            block = [128, 1024][(j + family_index) % 2]
            blocks = 3 if j in [1, 4] else 1
            phase = [0, 1, divisor - 1, divisor + 1,
                     2 * divisor + 1, 3 * divisor - 1, 5, 1][j]
            mask_kind = ['full', 'interior', 'one', 'empty'][
                (j + family_index) % 4]
            n = block * blocks
            lower, upper = {'full': (0, n), 'interior': (1, n - 1),
                            'one': (n // 2, n // 2 + 1),
                            'empty': (n // 2, n // 2)}[mask_kind]
            result.append(dict(family=family, divisor=divisor,
                period=[2, 3, 5, 7, 3, 5, 2, 2][j], radix=[3, 5, 7][j % 3],
                pitch=[7, 31, 129][(j + family_index) % 3], block=block,
                blocks=blocks, phase=phase, stride=1,
                bits=64 if (j + family_index) % 2 else 32,
                dynamic_phase=bool(j % 2), lower=phase + lower,
                upper=phase + upper, mask_kind=mask_kind,
                other=['nonzero', 'tensor', 'nan_tensor'][
                    (j + family_index) % 3]))
    # Boundaries straddling one radix digit, no full body, reversed empty
    # interval, and nonunit affine stride. These are algebraic families.
    for j in range(8):
        divisor = [3, 7, 31, 63, 65, 129, 65, 129][j]
        block = 128 if j % 2 == 0 else 1024
        phase = divisor - 1
        stride = 2 if j >= 6 else 1
        lower = phase + stride * (divisor // 2)
        upper = lower + (1 if j % 3 == 0 else 2 * stride)
        if j == 5:
            lower, upper = phase + 9, phase + 2
        result.append(dict(family=FAMILIES[j % len(FAMILIES)],
            divisor=divisor, period=3, radix=5, pitch=31,
            block=block, blocks=1, phase=phase, stride=stride,
            bits=64 if j % 2 else 32, dynamic_phase=True,
            lower=lower, upper=upper, mask_kind='reversed_empty' if j == 5
            else 'digit_boundary', other='nan_tensor' if j % 2 else 'tensor'))
    for case in result:
        case['origin_form'] = 'scalar_first'
    # Keep the scalar origin and the runtime phase as two separate tensor
    # splats in the frontend. Mathematically identical scalar-first inputs
    # alone would not exercise use-local affine-origin normalization.
    for index in [1, 11, 13, 15, 49, 51, 54, 55]:
        case = dict(result[index])
        case.update(origin_form='distributed', dynamic_phase=True)
        result.append(case)
    for i, case in enumerate(result):
        case['id'] = f'{i:02d}_{case["family"]}'
    return result


def make_kernel():
    # Triton resolves the language module through the function's globals.
    # Keep heavyweight imports out of the manifest-only/coordinator path.
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(P, O, PHASE, LOWER, UPPER, FAMILY: tl.constexpr,
               D: tl.constexpr, PERIOD: tl.constexpr, RADIX: tl.constexpr,
               PITCH: tl.constexpr, B: tl.constexpr, STRIDE: tl.constexpr,
               BITS: tl.constexpr, DYNAMIC: tl.constexpr,
               STATIC_PHASE: tl.constexpr, OTHER: tl.constexpr,
               ORIGIN_FORM: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)
        origin = tl.program_id(0) * B * STRIDE
        if BITS == 64:
            origin = origin.to(tl.int64)
        lane = tl.arange(0, B)
        if BITS == 64:
            lane = lane.to(tl.int64)
        if ORIGIN_FORM == 'distributed':
            x = origin + STRIDE * lane
            if DYNAMIC:
                x = x + PHASE
            else:
                x = x + STATIC_PHASE
        else:
            if DYNAMIC:
                origin = origin + PHASE
            else:
                origin = origin + STATIC_PHASE
            x = origin + STRIDE * lane
        if FAMILY == 'quotient_mod':
            offset = (x // D) % PERIOD
        elif FAMILY == 'dropped_digit':
            offset = x // (D * PERIOD) + PITCH * (x % D)
        elif FAMILY == 'periodic_gather':
            offset = x % D + D * (x // (D * PERIOD))
        elif FAMILY == 'permutation':
            offset = x % D + D * (x // (D * PERIOD)) + D * RADIX * ((x // D) % PERIOD)
        elif FAMILY == 'reverse_digit':
            offset = D - 1 - x % D + D * (x // (D * PERIOD))
        else:
            offset = x // D
        active = (x >= LOWER) & (x < UPPER)
        if OTHER == 'nonzero':
            other = tl.full((B,), -17.0, tl.float32)
        else:
            other = -17.0 + i.to(tl.float32) * .25
            if OTHER == 'nan_tensor':
                other = tl.where(i % 3 == 0, float('nan'), other)
        value = tl.load(P + offset, active, other=other)
        # Every logical result is observable, including original `other`.
        tl.store(O + i, value)
    return kernel


def addresses(case):
    d, p, q = case['divisor'], case['period'], case['radix']
    result = []
    for i in range(case['block'] * case['blocks']):
        x = case['phase'] + case['stride'] * i
        family = case['family']
        if family == 'quotient_mod': value = (x // d) % p
        elif family == 'dropped_digit': value = x // (d * p) + case['pitch'] * (x % d)
        elif family == 'periodic_gather': value = x % d + d * (x // (d * p))
        elif family == 'permutation': value = x % d + d * (x // (d * p)) + d * q * ((x // d) % p)
        elif family == 'reverse_digit': value = d - 1 - x % d + d * (x // (d * p))
        else: value = x // d
        result.append(value)
    return result


def conversion(ttir, adapter, active_lanes):
    """Classify the input load, excluding the always-contiguous output store."""
    def locations(text):
        mapping = {m[1]: (m[2], int(m[3]), int(m[4])) for m in re.finditer(
            r'^#loc(\d*) = loc\("([^"\n]+)":(\d+):(\d+)\)', text, re.M)}
        aliases = dict(re.findall(r'^#loc(\d*) = loc\("[^"\n]*"\(#loc(\d*)\)\)', text, re.M))
        for _ in range(len(aliases)):
            changed = False
            for name, target in aliases.items():
                if name not in mapping and target in mapping:
                    mapping[name] = mapping[target];changed = True
            if not changed: break
        return mapping
    def locate(line, mapping):
        m = re.search(r'loc\(#loc(\d*)\)', line)
        return mapping.get(m[1]) if m else None
    tloc, aloc = locations(ttir), locations(adapter)
    loads = [locate(line, tloc) for line in ttir.splitlines()
             if re.search(r'= tt.load\b', line)]
    definitions = {};external_arguments = set()
    for line in adapter.splitlines():
        if re.search(r'\bfunc.func\b', line):
            external_arguments.update(re.findall(r'(%[\w.]+)\s*:\s*memref<', line))
        m = re.match(r'^\s*(%[\w.]+)\s*=\s*([\w.]+)\b(.*)$', line)
        if m: definitions[m[1]] = (m[2], re.findall(r'%[\w.]+', m[3]))
    def root(value, depth=0):
        if depth > 32: return None
        if value not in definitions: return value
        op, args = definitions[value]
        if op in {'memref.cast', 'memref.subview', 'memref.reinterpret_cast',
                  'memref.view', 'memref.collapse_shape', 'memref.expand_shape'} and args:
            return root(args[0], depth + 1)
        return op
    def external(value): return root(value) in external_arguments
    kinds = collections.defaultdict(set)
    for line in adapter.splitlines():
        lc = locate(line, aloc)
        if lc is None: continue
        values = re.findall(r'%[\w.]+', line)
        if re.search(r'\bcall\s+@triton_(?:indirect|stride)_load', line):
            kinds[lc].add('indirect')
        elif 'memref.load' in line and len(values) > 1 and external(values[1]):
            kinds[lc].add('scalar')
        elif 'memref.copy' in line and values and external(values[0]):
            kinds[lc].add('structured')
        elif re.search(r'\bhivm\.(?:hir\.)?load\b', line):
            kinds[lc].add('structured')
    states = []
    for lc in loads:
        observed = kinds.get(lc, set()) if lc else set()
        if observed == {'structured'}: status = 'full_structured'
        elif 'structured' in observed and 'indirect' in observed: status = 'guarded_structured'
        elif 'scalar' in observed and 'indirect' in observed: status = 'guarded_scalar'
        elif observed == {'scalar'}: status = 'full_scalar'
        elif observed == {'indirect'}: status = 'retained'
        elif observed == {'scalar', 'structured'}: status = 'structured_and_scalar'
        else: status = 'unmapped'
        states.append(dict(location=lc, status=status, lowering_kinds=sorted(observed)))
    status = states[0]['status'] if len(states) == 1 else 'multiple_loads' if states else 'eliminated_empty' if active_lanes == 0 else 'unmapped'
    return dict(status=status, input_loads=states,
        warning='Static source-site coverage only; numerical success is independent. Unmapped is not counted as conversion.')


def worker(args):
    out = Path(args.out);case = json.loads(Path(args.case).read_text())
    row = dict(case=case, enabled=args.enabled == 'true', numerical_ok=False)
    binary = native_path();row['native_sha256_before'] = sha(binary)
    try:
        import torch
        import torch_npu  # noqa: F401
        torch.set_num_threads(1);torch.npu.set_device(0)
        indexes = torch.tensor(addresses(case), dtype=torch.int64)
        assert bool((indexes >= 0).all())
        n = len(indexes);size = int(indexes.max()) + 1
        source = ((torch.arange(size, dtype=torch.int64) * 37) % 10007).float() / 16
        i = torch.arange(n, dtype=torch.int64)
        x = case['phase'] + case['stride'] * i
        mask = (x >= case['lower']) & (x < case['upper'])
        other = torch.full((n,), -17.) if case['other'] == 'nonzero' else -17. + .25 * i.float()
        if case['other'] == 'nan_tensor': other = torch.where(i % 3 == 0, torch.full((n,), float('nan')), other)
        expected = torch.where(mask, source[indexes], other)
        device_source = source.npu()
        backing = torch.full((n + 64,), -12345., device='npu', dtype=torch.float32)
        output = backing[32:32+n]
        launch = make_kernel();started = time.perf_counter()
        compiled = launch[(case['blocks'],)](device_source, output,
            case['phase'], case['lower'], case['upper'], FAMILY=case['family'],
            D=case['divisor'], PERIOD=case['period'], RADIX=case['radix'],
            PITCH=case['pitch'], B=case['block'], STRIDE=case['stride'],
            BITS=case['bits'], DYNAMIC=case['dynamic_phase'], STATIC_PHASE=case['phase'],
            OTHER=case['other'], ORIGIN_FORM=case.get('origin_form', 'scalar_first'),
            optimize_dynamic_offset=True,
            enable_composite_index_linearization=row['enabled'],
            enable_mask_fallback_conversion=False)
        for stage in ['ttir', 'ttadapter', 'bcmlir']:
            text = compiled.asm.get(stage)
            if isinstance(text, str): (out / (stage + '.mlir')).write_text(text)
        torch.npu.synchronize()
        actual = backing.cpu()
        torch.testing.assert_close(actual[32:32+n], expected, rtol=0, atol=0, equal_nan=True)
        assert bool((actual[:32] == -12345.).all()), 'store modified leading guard'
        assert bool((actual[32+n:] == -12345.).all()), 'store modified trailing guard'
        torch.testing.assert_close(device_source.cpu(), source, rtol=0, atol=0)
        row.update(numerical_ok=True, active_lanes=int(mask.sum()),
            duplicate_active_addresses=int(mask.sum())-len(set(indexes[mask].tolist())),
            first_launch_and_sync_s=time.perf_counter()-started,
            conversion=conversion(compiled.asm.get('ttir', ''), compiled.asm.get('ttadapter', ''), int(mask.sum())),
            output_guards_unchanged=True, source_unchanged=True)
    except Exception:
        row['error'] = traceback.format_exc()
    row['native_sha256_after'] = sha(binary)
    row['compiler_unchanged'] = row['native_sha256_before'] == row['native_sha256_after']
    row['ok'] = row['numerical_ok'] and row['compiler_unchanged']
    (out / 'result.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)
    return int(not row['ok'])


def coordinator(args):
    out = Path(args.out).resolve()
    if WORKSPACE not in out.parents:
        raise ValueError('All outputs must be inside /home/oyhj/triton_cann')
    out.mkdir(parents=True, exist_ok=True)
    manifest = cases()
    if args.only: manifest = [c for c in manifest if c['id'] in args.only]
    if not manifest: raise ValueError('No cases selected')
    if args.list:
        print(json.dumps(manifest, indent=2));return 0
    binary = native_path();frozen = sha(binary)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    os.environ['ASCEND_RT_VISIBLE_DEVICES'] = str(args.device)
    from composite_test_resources import wait_exclusive
    wait_exclusive('hierarchical_correctness_suite', out)
    rows = []
    versions = ['false', 'true'] if args.enabled == 'both' else [args.enabled]
    for case in manifest:
        for version in versions:
            if sha(binary) != frozen: raise RuntimeError('Compiler changed during the suite')
            folder = out / case['id'] / version;folder.mkdir(parents=True, exist_ok=True)
            case_path = folder / 'case.json';case_path.write_text(json.dumps(case, indent=2))
            env = os.environ.copy()
            env.update(PYTHONDONTWRITEBYTECODE='1', TRITON_CACHE_DIR=str(folder / 'cache'),
                TRITON_DUMP_DIR=str(folder / 'dump'), TMPDIR=str(folder / 'tmp'),
                ASCEND_PROCESS_LOG_PATH=str(folder / 'ascend-log'),
                ASCEND_WORK_PATH=str(folder / 'ascend-work'), ASCEND_CACHE_PATH=str(folder / 'ascend-cache'))
            Path(env['TMPDIR']).mkdir(exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()), '--worker',
                       '--case', str(case_path), '--out', str(folder), '--enabled', version]
            with (folder / 'worker.log').open('w') as log:
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, cwd=str(WORKSPACE))
                try: code = proc.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try: proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL);proc.wait()
                    code = 'timeout'
            path = folder / 'result.json'
            row = json.loads(path.read_text()) if path.exists() else dict(case=case, enabled=version == 'true', ok=False, numerical_ok=False)
            row.update(process_exit=code, artifact_dir=str(folder))
            if code != 0: row.update(ok=False, process_error='worker timeout' if code == 'timeout' else 'worker failed')
            rows.append(row)
            report = dict(native_library=str(binary), native_sha256_before=frozen,
                native_sha256_after=sha(binary), script_sha256=sha(__file__),
                scope='64 algebraic/syntax cases; compile + device numerical/guard checks. No performance claims.',
                cases_planned=len(manifest)*len(versions), cases_completed=len(rows),
                failures=sum(not r['ok'] for r in rows),
                conversion_counts=dict(collections.Counter(r.get('conversion', {}).get('status', 'compile_or_runtime_error') for r in rows)), rows=rows)
            (out / 'report.json').write_text(json.dumps(report, indent=2))
            print(json.dumps(dict(case=case['id'], enabled=version, ok=row['ok'], conversion=row.get('conversion', {}).get('status'), process_exit=code)), flush=True)
    return int(any(not r['ok'] for r in rows) or sha(binary) != frozen)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--enabled', choices=['true', 'false', 'both'], default='true')
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--case', help=argparse.SUPPRESS)
    parsed = parser.parse_args()
    raise SystemExit(worker(parsed) if parsed.worker else coordinator(parsed))
