"""Observe or SHA-collect the same Linux storage-control container; no retries."""
from pathlib import Path
import argparse,base64,datetime,hashlib,json,shlex,subprocess
HERE=Path(__file__).resolve().parent
REMOTE=r'''
from pathlib import Path
import subprocess,time,json,hashlib,base64
root=Path('/home/lbin/rbf-reader-cache-real0032-transport-control-20261028')
state=json.loads(subprocess.check_output(['docker','inspect',root.name],text=True))[0]['State']
logs=subprocess.run(['docker','logs',root.name],capture_output=True)
out=dict(at=time.time(),state=state,files={},skipped_large_private_scratch=[])
if state['Running']:
 out.update(last_logs=logs.stdout.decode().splitlines()[-3:],stderr=logs.stderr.decode())
else:
 for f in root.rglob('*'):
  if not f.is_file():continue
  assert not f.is_symlink()
  if f.stat().st_size>1024**2:
   out['skipped_large_private_scratch'].append(dict(path=str(f.relative_to(root)),bytes=f.stat().st_size));continue
  raw=f.read_bytes();out['files'][str(f.relative_to(root))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
 for name,raw in [('container.stdout.log',logs.stdout),('container.stderr.log',logs.stderr)]:
  out['files'][name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
print(json.dumps(out))
'''

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
 assert not any(x.is_symlink() for x in (a.output,*a.output.parents));a.output.mkdir(exist_ok=False)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 (a.output/'SSH-observation.json').write_text(json.dumps(dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
 assert r.returncode==0,r.stderr
 d=json.loads(r.stdout)
 if d['state']['Running']:
  print(json.dumps({k:v for k,v in d.items() if k!='files'}));return
 manifest={}
 for name,spec in d['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  dest=a.output/'readback'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  raw=base64.b64decode(spec['base64'],validate=True)
  assert hashlib.sha256(raw).hexdigest()==spec['sha256'] and len(raw)==spec['bytes']
  with dest.open('xb') as f:f.write(raw)
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==spec['sha256']
  manifest[name]={k:spec[k] for k in ['bytes','sha256']}
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),actual_SSH_exit_code=0,actual_container_exit_code=d['state']['ExitCode'],
  all_small_output_and_source_bytes_SHA_read_back=True,files=manifest,skipped_large_private_scratch=d['skipped_large_private_scratch'],
  automatic_retry=False,teacher_targets_recomputed=False)
 (a.output/'complete-small-output-readback.json').write_text(json.dumps(proof,indent=2)+'\n')
 assert d['state']['ExitCode']==0,'Failure preserved; no automatic retry'
 assert d['skipped_large_private_scratch']==[]
 root=a.output/'readback';result=json.loads((root/'output/full0032-storage-byte-comparison/result.json').read_bytes())
 terminal=json.loads((root/'output/entry-terminal.json').read_bytes());qualified=json.loads((root/'output/qualified-Linux-storage-only.json').read_bytes())
 assert terminal['failure'] is None and result['all_witnesses_compared']==21861
 assert result['all_legacy_SQL_bytes_equal'] and result['all_raw_witness_SHA_passed']
 assert qualified['successful_private_scratch_released'] and qualified['original_compressed_input_preserved']
 for name in ['original_reader.py','candidate_reader.py','qualified_linux_real0032_entry.py','qualified_linux_real0032_compare_core.py','qualified-linux-real0032-contract.json']:
  assert (root/name).read_bytes()==(HERE/name).read_bytes()
 proof.update(real_Linux_witnesses=21861,all_legacy_SQL_bytes_equal=True,original_compressed_input_preserved=True,
  successful_private_scratch_released=True,hot_query_timings=result['hot_window_timings'],teacher_numeric_acceptance=False,
  teacher_targets_recomputed=False,end_to_end_teacher_speedup_proven=False,existing0060_modified=False,A100_modified=False)
 (a.output/'qualified-real-Linux-storage-readback.json').write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(actual_container_exit_code=0,witnesses=21861,hot_query_timings=result['hot_window_timings'],all_SQL_bytes_equal=True)))

if __name__=='__main__':main()
