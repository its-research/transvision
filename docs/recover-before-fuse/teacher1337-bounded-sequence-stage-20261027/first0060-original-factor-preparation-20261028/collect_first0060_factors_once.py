"""Read back one immutable completed factor attempt; never restart it."""
from pathlib import Path
import argparse,base64,datetime,hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
import importlib.util, math

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def qualified_target():
 spec=importlib.util.spec_from_file_location('first0060_original_launch_gates',P/'launch_after_qualified0060_once.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 proof=mod.target_admitted();assert proof is not None,'Original0060 target audit is not qualified yet'
 return proof

def validate_result(result,terminal,contract):
 assert terminal['failure'] is None and terminal['automatic_retry'] is False
 assert math.isfinite(terminal['elapsed_seconds']) and terminal['elapsed_seconds']>=0
 assert result['seed']==1337 and result['source_task']==contract['source_task']
 assert result['total_rows']==9835 and len(result['cases'])==1
 assert result['original_factor_source_SHA']=='6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'
 assert result['original_factor_function_SHA']=='349423d30e6cff74efc13e0e3b1838e544d9f677193b176b0e437f126774c740'
 assert result['reader_pins']=={'compact_teacher_reader.py':'56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10','verify_compact_teacher_collection.py':'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4'}
 assert result['original_ATOL_RTOL']==[1e-4,1e-4] and result['teacher_target_oracles_reexecuted'] is False
 row=result['cases'][0];case=contract['cases'][0]
 assert row['sequence']==case['sequence']=='0060'
 for key in ['original_database_SHA','physical_compact_SHA']:assert row[key]==case[key]
 factor=row['original_factor_report'];assert factor['rows']==9835 and factor['atol']==factor['rtol']==1e-4
 assert math.isfinite(factor['max_abs_error']) and factor['max_abs_error']>=0
 assert row['observations_and_potentials_original_typed_digests_passed'] and row['original_reader_success_scratch_cleanup']
 assert row['teacher_target_oracles_reexecuted'] is False
 return row

REMOTE=r'''
from pathlib import Path
import subprocess,json,hashlib,base64,time,shutil
root=Path('/home/lbin/rbf-original1337-first0060-factors-20261028')
name=root.name
state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]['State']
record=dict(at=time.time(),state=state,disk_free=shutil.disk_usage(root).free,files={})
if state['Running']:
 record['completed_sequences']=[p.stem[7:] for p in (root/'output/numeric').glob('factor-*.json')]
else:
 paths=list(root.glob('*.json'))+[root/'entry.py']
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
  assert not any(x.is_symlink() for x in (a.output,*a.output.parents))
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
 contract=P/'contract.json'
 target=qualified_target()
 row=validate_result(result,terminal,json.loads(contract.read_bytes()))
 assert (root/'contract.json').read_bytes()==contract.read_bytes()
 assert (root/'entry.py').read_bytes()==(P/'run_first0060_compact_factors_once.py').read_bytes()
 for c in result['cases']:
  assert c['original_factor_report']['atol']==c['original_factor_report']['rtol']==1e-4
  assert c['observations_and_potentials_original_typed_digests_passed'] and c['original_reader_success_scratch_cleanup']
 assert sum(c['original_factor_report']['rows'] for c in result['cases'])==9835
 admission=json.loads((root/'launch-admission.json').read_bytes())
 assert admission['target_audit']==target and admission['new_resource_caps'] is False
 launch=json.loads((root/'launch-observation.json').read_bytes());assert launch['actual_launch_exit_code']==0 and launch['target_audit']==target
 assert json.loads((root/'output/numeric/factor-0060.json').read_bytes())==row
 for name,spec in manifest.items():assert sha(root/name)==spec['sha256']
 proof.update(target_audit=target,total_rows=9835,cases=result['cases'],original_ATOL_RTOL=[1e-4,1e-4],elapsed_seconds=terminal['elapsed_seconds'],teacher_targets_reexecuted=False,A100_modified=False,full46_accepted=False,priority_training_admitted=False)
 (a.output/'qualified-first0060-factor-readback.json').write_text(json.dumps(proof,indent=2)+'\n')
 print(json.dumps(dict(container_exit_code=0,rows=9835,elapsed=terminal['elapsed_seconds'],cases=result['cases'])))
if __name__=='__main__':main()
