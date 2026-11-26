"""Compile-only coverage for partially structured loads with a masked axis."""
import argparse, hashlib, json, traceback
from pathlib import Path
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
import triton._C.libtriton as native


@triton.jit
def partial(P, O, LOW, HIGH, COLS, BX: tl.constexpr, BY: tl.constexpr,
            TAIL: tl.constexpr, ELEMENT_OTHER: tl.constexpr):
    row = tl.arange(0, BX)[:, None]
    col = tl.arange(0, BY)[None, :]
    pointer = P + ((row * row) % 7) * BY + col
    mask = (row >= LOW) & (row < HIGH)
    if TAIL:
        mask = mask & (col < COLS)
    other = -17. + row * .25 + col * .5 if ELEMENT_OTHER else -17.
    value = tl.load(pointer, mask, other=other)
    tl.store(O + row * BY + col, value)


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for enabled in (False, True):
        for tail in (False, True):
            for width in (16, 32, 64):
                row = dict(enabled=enabled, tail=tail, width=width,
                           element_other=args.element_other)
                try:
                    kernel = triton.compile(
                        triton.compiler.ASTSource(
                            partial,
                            signature=dict(P='*fp32', O='*fp32', LOW='i32', HIGH='i32', COLS='i32'),
                            constexprs=dict(BX=8, BY=width, TAIL=tail,
                                            ELEMENT_OTHER=args.element_other)),
                        target=GPUTarget('npu', 'Ascend950PR_9579', 0),
                        options=dict(optimize_dynamic_offset=True,
                                     enable_composite_index_linearization=enabled,
                                     enable_mask_fallback_conversion=False))
                    path = out / f'{enabled}-{tail}-{width}.ttadapter'
                    path.write_text(kernel.asm['ttadapter'])
                    row.update(ok=True, adapter=str(path))
                except Exception:
                    row.update(ok=False, error=traceback.format_exc())
                rows.append(row)
                print(json.dumps(row), flush=True)
                (out / 'report.json').write_text(json.dumps(dict(
                    native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                    rows=rows), indent=2))
    return int(any(not r['ok'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--element-other', action='store_true')
    raise SystemExit(main(parser.parse_args()))
