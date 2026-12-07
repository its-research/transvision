"""Read back one immutable completed factor attempt; never restart it."""
from pathlib import Path
import argparse,base64,datetime,hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
REMOTE=r'''
from pathlib import Path
import subprocess,json,hashlib,base64,time,shutil
root=Path('/home/lbin/rbf-original1337-three-compact-factor-first-20261028')
name=root.name+'-numeric'
state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]['State']
record=dict(at=time.time(),state=state,disk_free=shutil.disk_usage(root).free,files={})
if state['Running']:
 record['completed_sequences']=[p.stem[7:] for p in (root/'output/numeric').glob('factor-*.json')]
else:
 paths=list(root.glob('*.json'))+[root/'runner.py']
 paths+=list((root/'output/numeric').glob('*.json'))+list((root/'output/software-control').glob('*.json'))
 for p in paths:
  assert not p.is_symlink() and p.stat().st_size<1024**2
  data=p.read_bytes();record['files'][str(p.relative_to(root))]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),base64=base64.b64encode(data).decode())
 logs=subprocess.run(['docker','logs',name],capture_output=True)
 for k,data in [('container.stdout.log',logs.stdout),('container.stderr.log',logs.stderr)]:
  record['files'][k]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),base64=base64.b64encode(data).decode())
print(json.dumps(record))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse')
 a.output.mkdir(exist_ok=False)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 (a.output/'SSH-observation.json').write_text(json.dumps(dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
 assert r.returncode==0,r.stderr
 d=json.loads(r.stdout)
 if d['state']['Running']:
  print(json.dumps({k:v for k,v in d.items() if k!='files'}));return
 manifest={}
 for name,spec in d['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  p=a.output/'readback'/rel;p.parent.mkdir(parents=True,exist_ok=True)
  data=base64.b64decode(spec['base64'],validate=True)
  assert len(data)==spec['bytes'] and hashlib.sha256(data).hexdigest()==spec['sha256']
  with p.open('xb') as f:f.write(data)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==spec['sha256']
  manifest[name]={k:spec[k] for k in ['bytes','sha256']}
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),actual_SSH_exit_code=0,actual_container_exit_code=d['state']['ExitCode'],all_output_bytes_SHA_read_back=True,files=manifest,automatic_retry=False)
 (a.output/'complete-readback.json').write_text(json.dumps(proof,indent=2)+'\n')
 assert d['state']['ExitCode']==0,'failed output preserved, no automatic retry'
 root=a.output/'readback';result=json.loads((root/'output/numeric/result.json').read_bytes())
 terminal=json.loads((root/'output/numeric/terminal.json').read_bytes())
 assert terminal['failure'] is None
 assert result['total_rows']==7251 and len(result['cases'])==3
 assert {v['sequence'] for v in result['cases']}=={'0032','0047','0079'}
 contract=P/'original-three-compact-factor-first-preparation-20261028/contract.json'
 assert (root/'contract.json').read_bytes()==contract.read_bytes()
 assert (root/'runner.py').read_bytes()==(P/'run_original_three_compact_factors_once.py').read_bytes()
 for c in result['cases']:
  assert c['original_factor_report']['atol']==c['original_factor_report']['rtol']==1e-4
  assert c['observations_and_potentials_original_typed_digests_passed'] and c['original_reader_success_scratch_cleanup']
 assert sum(c['original_factor_report']['rows'] for c in result['cases'])==7251
 proof.update(total_rows=7251,cases=result['cases'],original_ATOL_RTOL=[1e-4,1e-4],elapsed_seconds=terminal['elapsed_seconds'],teacher_targets_reexecuted=False,A100_modified=False,full46_accepted=False,priority_training_admitted=False)
 (a.output/'qualified-three-factor-readback.json').write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(container_exit_code=0,rows=7251,elapsed=terminal['elapsed_seconds'],cases=result['cases'])))
if __name__=='__main__':main()
