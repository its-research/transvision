"""One explicitly authorized pair plus independent reader, preserve all failures."""
from pathlib import Path
import argparse,datetime,json,subprocess,sys,time,traceback
H=Path(__file__).absolute().parent
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--manifest-sha256',required=True);ap.add_argument('--authorization',required=True);a=ap.parse_args()
 meta=Path('/output/supervision');meta.mkdir();begin=time.monotonic();phase='numeric_pair';numeric=reader=None
 save(meta/'start.json',dict(at=now(),manifest_SHA256=a.manifest_sha256,automatic_retry=False))
 try:
  argv=[sys.executable,'-B',str(H/'compare_once.py'),'--manifest',a.manifest,'--manifest-sha256',a.manifest_sha256,'--authorization',a.authorization,'--database','/input/original0087.sqlite','--output','/output/once']
  with (meta/'pair.stdout.log').open('xb') as out,(meta/'pair.stderr.log').open('xb') as err:numeric=subprocess.run(argv,stdout=out,stderr=err).returncode
  save(meta/'pair-exit.json',dict(at=now(),exit_code=numeric,wall_seconds=time.monotonic()-begin))
  if numeric==0:
   phase='independent_complete_readback'
   with (meta/'reader.stdout.log').open('xb') as out,(meta/'reader.stderr.log').open('xb') as err:reader=subprocess.run([sys.executable,'-B',str(H/'independent_readback.py'),'--output','/output/once','--manifest',a.manifest,'--manifest-sha256',a.manifest_sha256],stdout=out,stderr=err).returncode
   save(meta/'reader-exit.json',dict(at=now(),exit_code=reader,wall_seconds=time.monotonic()-begin))
 except BaseException:save(meta/'failure.json',dict(at=now(),phase=phase,traceback=traceback.format_exc(),automatic_retry=False))
 ok=numeric==reader==0
 save(meta/'terminal.json',dict(at=now(),status='completed' if ok else 'failed',numeric_exit_code=numeric,reader_exit_code=reader,wall_seconds=time.monotonic()-begin,automatic_retry=False,scope='single_original0087_control_not_full46_or_live_switch'))
 raise SystemExit(0 if ok else 1)
if __name__=='__main__':main()
