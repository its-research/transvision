"""Linux-only readback of the same actual independent Task; no experiment runs."""
from pathlib import Path
import argparse,datetime,hashlib,json,sys,os

B=Path('/Volumes/Data/test/recover-before-fuse')
U=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030'
HERE=Path(__file__).resolve().parent
ENTRY_SHA='f50586f20c6ab11e834de2484df309309ef83991930c4b12a39daba4b3efd1a0'
PRODUCER_SHA='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
PINS={'validate_unit6_registered_terminal_candidate.py':'27d60d47e5005e96e486cf20742a574435187a2c85be5b13877c26dbf55fe909',
 'collect_composite_resource_candidate.py':'19f23bfa175bcc9017fbf98f82c039be26c0fe48015324348ca412bebdbdf828',
 'composite_resource_source_gate_candidate.py':'a706efb97dd6c90de693170fa4f03c4fa3e7451ee43ff4b6e3db86622a5e58f8'}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def source_checks():
 assert sys.platform=='linux' and not sys.flags.optimize
 for name,pin in PINS.items():assert sha(HERE/name)==pin
 assert sha(HERE/'manifest.json')=='3ca04146e350d575cca17bb7b6d391b21e561e61e7b3a787dc90157f6472e31c'
 assert sha(HERE/'original-source-manifest-ece23a7a.json')=='ece23a7afe2061b265b2b61078f7f18e527452fd8d1fbd89e6098a7bc948998f'

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-check-only',action='store_true');a=ap.parse_args();source_checks()
 if a.source_check_only:
  print(json.dumps(dict(reader_and_input_source_locks_passed=True,Task_or_HTTP_contacted=False,numeric_or_model_executed=False)));return
 record=HERE/'native-independent-dispatch-once-20261103/submission.json'
 if not record.exists():print(json.dumps(dict(held_same_independent_submission_missing=True,Task_created=False)));return
 sub=json.loads(record.read_bytes());assert sub['entry_sha256']==ENTRY_SHA and sub['additional_scientific_attempts'] is False
 original=json.loads((U/'unit6-submission.json').read_bytes())
 assert original['task_id']==sub['source_task'] and original['source_sha256']==PRODUCER_SHA and original['unit_index']==6
 os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 assert Session.get_api_server_host()=='http://10.100.35.118:8008' and Session.get_files_server_host()=='http://10.100.34.118:8081'
 sys.path.insert(0,str(HERE))
 from collect_composite_resource_candidate import read_artifact
 from validate_unit6_registered_terminal_candidate import validate,OUT,key
 task=Task.get_task(task_id=sub['task_id']);task.reload()
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==ENTRY_SHA
 assert json.loads(task.get_parameters()['General/producer_submission_json'])==original
 if str(task.status) not in ['completed','failed','stopped']:
  print(json.dumps(dict(task_id=task.id,status=str(task.status),held_same_task_not_terminal=True)));return
 worker=task.data.last_worker
 assert worker in {'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
 producer=Task.get_task(task_id=original['task_id']);producer.reload()
 assert hashlib.sha256(producer.data.script.diff.encode()).hexdigest()==PRODUCER_SHA
 assert str(producer.status)=='completed'
 names={n for n in task.artifacts if n=='retained-native-full-SHA-inventory' or n.startswith('independent-')}
 required={'retained-native-full-SHA-inventory',key('API-terminal.json'),key('verification/authorized-unit6-complete.json'),key(OUT+'unit6-six-checks-terminal-full-readback.json'),key(OUT+'unit6-six-checks-summary.json'),key(OUT+'strict-case-index.json'),key(OUT+'strict-case-join.json'),key(OUT+'binding.json'),key(OUT+'terminal.json')}
 if str(task.status)=='completed' and not required<=names:
  print(json.dumps(dict(task_id=task.id,held_required_registration_missing=sorted(required-names),source_assets_preserved=True,full81_accepted=False)));return
 snapshot={n:(task.artifacts[n].url,task.artifacts[n].size,task.artifacts[n].hash) for n in names}
 status=str(task.status);output=HERE/'native-independent-registered-readback-once-20261103'
 assert not output.exists() and not any(p.is_symlink() for p in [output,*output.parents]);output.mkdir()
 save(output/'first-observation.json',dict(task_id=task.id,source_task=producer.id,status=status,registered=snapshot,automatic_retry=False))
 try:
  raw={}
  for n in sorted(names):
   assert Path(n).name==n
   body=read_artifact(task.artifacts[n],Session(),requests.get)
   p=output/(n+'.registered-bytes')
   with p.open('xb') as f:f.write(body)
   assert sha(p)==task.artifacts[n].hash;raw[n]=body
  task.reload();producer.reload()
  assert str(task.status)==status and str(producer.status)=='completed'
  assert task.data.last_worker==worker
  assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==ENTRY_SHA and hashlib.sha256(producer.data.script.diff.encode()).hexdigest()==PRODUCER_SHA
  assert json.loads(task.get_parameters()['General/producer_submission_json'])==original
  assert names=={n for n in task.artifacts if n=='retained-native-full-SHA-inventory' or n.startswith('independent-')}
  assert all((task.artifacts[n].url,task.artifacts[n].size,task.artifacts[n].hash)==snapshot[n] for n in names)
  if status!='completed':
   result=dict(task_id=task.id,status=status,terminal_failure_artifacts_full_SHA_preserved=True,complete_unit6_qualified=False,automatic_retry=False)
  else:
   units=B/'V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json'
   result=validate(task_id=task.id,producer_id=producer.id,actual_entry_source=task.data.script.diff.encode(),actual_producer_source=producer.data.script.diff.encode(),registered_artifact_bytes=raw,execution_units_raw=units.read_bytes(),original_source_manifest_raw=(HERE/'original-source-manifest-ece23a7a.json').read_bytes(),delta_manifest_raw=(HERE/'manifest.json').read_bytes())
   result.update(actual_Task_sources_and_parameters_bound=True,registered_and_saved_report_full_SHA_verified=True,numeric_or_model_rerun=False)
  result['at']=datetime.datetime.now(datetime.timezone.utc).isoformat();save(output/'complete-registered-readback.json',result);print(json.dumps(result))
 except BaseException as error:
  save(output/'readback-failure.json',dict(error_type=type(error).__name__,source_and_partial_files_preserved=True,automatic_retry=False));raise
if __name__=='__main__':main()
