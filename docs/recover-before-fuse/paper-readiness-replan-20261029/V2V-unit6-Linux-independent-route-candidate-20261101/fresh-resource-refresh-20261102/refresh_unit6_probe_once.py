"""112 SDK controller: one supplemental probe, unchanged source and resource checks."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,sys,copy
R=Path(__file__).resolve().parent
U=R.parent.parent/'V2V-unit6-held-original-complete-preparation-20261030'
API='http://10.100.35.118:8008';FILES='http://10.100.34.118:8081'
PROBE='2f4c9c52b6431386c5b3239de849b54d7a58aef3ba9ed88d1f707510fa4c1342'
COLLECTOR='908d88393abb9615e36a8c9bec8ef591ffbc68c0a13b286db0fe1df8d84ecf4a'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,row):
 with Path(p).open('x') as f:json.dump(row,f,indent=2,allow_nan=False)
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def validate(g):
 assert g['kind']=='V2V_unit6_fresh_resource_probe_supplement_once_20261102' and g['approved'] is True
 assert type(g['maximum_new_probe_attempts']) is int and g['maximum_new_probe_attempts']==1
 assert g['probe_source_SHA256']==PROBE and g['original_collector_SHA256']==COLLECTOR
 assert g['previous_probe_task']=='ff79b68774dd4fec9680fb7c2ab69bf0'
 assert g['API']==API and g['FILES']==FILES and g['freshness_seconds']==900
 assert g['original_thresholds_preserved'] is True and g['old_attempt_records_preserved'] is True
 assert g['automatic_retry'] is False and g['model_or_event_recomputation_in_this_probe'] is False
 assert g['no_new_production_attempt_granted_by_this_supplement'] is True
 assert g['direct_user_instruction'].strip()
 return g
def source_bindings():
 assert sys.platform=='linux' and not sys.flags.optimize
 g=validate(json.loads((R/'authorization.json').read_bytes()))
 assert sha(U/'readonly_four_gpu_resources.py')==PROBE
 assert sha(U/'collect_four_card_probe_once.py')==COLLECTOR
 assert sha(U/'dispatch_unit6_once.py')=='287ad2f0fc08b56c0e118b132cf8d1b4c1710f1fe7691bf44613e78832e96e95'
 return g

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['dispatch','collect'],required=True);a=ap.parse_args()
 g=source_bindings()
 sys.path.insert(0,str(U))
 os.environ['CLEARML_API_HOST']=API;os.environ['CLEARML_FILES_HOST']=FILES
 from clearml import Task
 from clearml.backend_api.session import Session
 assert Session.get_api_server_host().rstrip('/')==API and Session.get_files_server_host().rstrip('/')==FILES
 def api(s,act,p):
  r=Session().send_request(s,act,json=p);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
 statefile=R/'readonly-four-card-resource-probe-submission.json'
 original=load('unchanged_original_unit6_routing',U/'dispatch_unit6_once.py')
 if a.stage=='collect':
  assert statefile.exists()
  if (R/'supplemental-probe-terminal.json').exists():
   print((R/'supplemental-probe-terminal.json').read_text());return
  # Original numerical/resource/UUID predicates and download SHA are unchanged;
  # only its attempt storage directory is rebound to this separate new namespace.
  m=load('unchanged_original_probe_collector',U/'collect_four_card_probe_once.py');m.P=R
  result=m.main()
  if result.get('collected') is False:
   print(json.dumps(result));return
  assert result['full_SHA_readback_verified'] and result['physical_GPU_set_verified']
  sample=datetime.datetime.fromisoformat(result['resources']['at'])
  age=(datetime.datetime.now(datetime.timezone.utc)-sample).total_seconds()
  result.update(sample_age_seconds=age,fresh_under900_seconds=0<=age<900,
                supplemental_attempt=True,previous_probe_task=g['previous_probe_task'],
                production_or_independent_execution_started=False)
  save(R/'supplemental-probe-terminal.json',result);print(json.dumps(result));return
 assert not statefile.exists() and not (R/'probe-execution-once.json').exists()
 old=Task.get_task(task_id=g['previous_probe_task']);old.reload()
 assert str(old.status)=='completed' and hashlib.sha256(old.data.script.diff.encode()).hexdigest()==PROBE
 original.original_predecessor()
 observed=original.resources(api)
 prior=Task.get_task(task_id=original.PARENT);prior.reload();assert str(prior.status)=='completed'
 args=prior.data.to_dict()['container'].get('arguments','');assert all(x not in args for x in ['--gpus','--cpus','--memory'])
 name='V2V unit6 fresh readonly resource probe supplemental once 20261102'
 assert not Task.get_tasks(project_name=prior.get_project_name(),task_name='^'+name+'$')
 source=(U/'readonly_four_gpu_resources.py').read_text();assert hashlib.sha256(source.encode()).hexdigest()==PROBE
 save(R/'probe-execution-once.json',dict(at=now(),grant_SHA256=sha(R/'authorization.json'),source_SHA256=PROBE,automatic_retry=False))
 state=dict(at=now(),status='create_requested',unit_index=6,source_sha256=PROBE,resources=observed,automatic_retry=False,previous_probe_task=old.id)
 save(statefile,state)
 def update():statefile.write_text(json.dumps(state,indent=2))
 try:
  t=Task.clone(source_task=prior,name=name);state.update(task_id=t.id,status='created');update()
  script=copy.deepcopy(prior.data.script.to_dict());script.update(repository='',entry_point='readonly_four_gpu_resources.py',working_dir='.',diff=source)
  api('tasks','edit',{'task':t.id,'script':script});t.set_parameters({});t.output_uri=FILES
  t.set_tags(['V2V','unit6','resource-probe','supplemental-once','readonly','20261102'])
  t.reload();assert t.data.script.diff==source and t.data.to_dict()['container']==prior.data.to_dict()['container']
  assert t.output_uri==FILES
  state.update(resources=original.resources(api),status='enqueue_requested');update()
  Task.enqueue(t,queue_id=original.QUEUE);t.reload();state['status']=str(t.status);update()
 except BaseException:
  state['failure_preserved_no_retry']=True;update();raise
 print(json.dumps(state))
if __name__=='__main__':main()
