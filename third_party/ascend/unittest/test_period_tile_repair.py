"""Native period/tile regressions; no device initialization is performed.
Run with --python-root <built-checkout>/python --out <new-output-directory>.
"""
from pathlib import Path
import argparse,json,re,sys

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--python-root',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True)
 args=p.parse_args();sys.path.insert(0,str(args.python_root.resolve()))
 from triton._C.libtriton import ir,ascend,buffer_ir
 import triton._C.libtriton as native
 assert Path(native.__file__).resolve()==(args.python_root/'triton/_C/libtriton.so').resolve()
 args.out.mkdir(parents=True,exist_ok=False)
 ctx=ir.context();ir.load_dialects(ctx);buffer_ir.load_dialects(ctx);ascend.ir.load_dialects(ctx);ascend.load_dialects(ctx)
 data=Path(__file__).with_name('period_tile_repair_cases');results=[]
 def convert(path):
  module=ir.parse_mlir_module(str(path),ctx);pm=ir.pass_manager(ctx)
  ascend.passes.ttir.add_triton_to_structure(pm,False,True)
  pm.run(module,'period_tile_repair_regression');return str(module)
 for case in json.loads((data/'cases.json').read_text()):
  text=convert(data/(case['name']+'.mlir'));output=args.out/(case['name']+'.mlir');output.write_text(text)
  assert convert(output)==text,(case['name'],'non-idempotent')
  tensor_period=sum(bool(re.search(r'arith\.(?:divsi|remsi).*tensor<',line)) for line in text.splitlines())
  if case.get('expect_no_tensor_divrem'):assert tensor_period==0,case['name']
  if case.get('expect_retained_tensor_divrem'):assert tensor_period>0,case['name']
  if 'expect_no_divrem' in case:assert bool(re.search(r'arith\.(?:divsi|remsi)',text))!=case['expect_no_divrem'],case['name']
  if 'expect_segmented' in case:assert bool(text.count('tts.segmented'))==case['expect_segmented'],case['name']
  if case.get('expect_no_multiaxis_mask_union'):assert not re.search(r'arith\.ori[^\n]*tensor<\d+x\d+x',text),case['name']
  results.append(dict(name=case['name'],status='pass',tensor_divrem=tensor_period))
 (args.out/'results.json').write_text(json.dumps(results,indent=2))
 print(json.dumps(dict(passed=len(results),device_test=False)))

if __name__=='__main__':main()
