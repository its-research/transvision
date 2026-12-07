import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,time,resource,hashlib
from pathlib import Path
import original_oracle as original
import candidate
ROOT=Path(__file__).resolve().parent
DB=ROOT/'sequence0002.sqlite'
SHA='f096621a8aa3808f134b9dadafa61f2ae6db474b793ea6583586e20bcccda831'
def cpu():
 a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN)
 return a.ru_utime+a.ru_stime+b.ru_utime+b.ru_stime
def main():
 # A prior sampled equality check is necessary but is not full acceptance.
 assert json.loads((ROOT/'benchmark-result.json').read_text())['exact_recomputed_state_parity']
 results={}
 for mode in ('original','cached8'):
  start=time.monotonic();c0=cpu()
  if mode=='original':report=original.verify_database(DB,SHA,lambda r:print(json.dumps({'mode':mode,'progress':r}),flush=True))
  else:report,_=candidate.verify_database(DB,SHA,workers=8)
  wall=time.monotonic()-start;used=cpu()-c0
  results[mode]={'report':report,'wall_seconds':wall,'CPU_seconds':used,'effective_cores':used/wall}
  (ROOT/f'full-{mode}.json').write_text(json.dumps(results[mode],indent=2))
  print(json.dumps({'mode':mode,'wall_seconds':wall,'CPU_seconds':used,'stage':'complete'}),flush=True)
 assert results['original']['report']==results['cached8']['report']
 (ROOT/'full-comparison.json').write_text(json.dumps({'results':results,'full_report_exact':True,'scope':'rank2 sequence0002 fresh-state oracle only; not all five semantic oracles'},indent=2))
if __name__=='__main__':main()
