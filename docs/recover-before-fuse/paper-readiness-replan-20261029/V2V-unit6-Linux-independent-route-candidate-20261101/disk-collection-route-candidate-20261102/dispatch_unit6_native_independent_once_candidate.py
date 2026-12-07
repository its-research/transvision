"""Linux SDK-only candidate for the already-authorized independent once.

Separate permission is mandatory for publishing the new API entry. Runtime
entry retains the original exact C/E, capacity and six-oracle once gates.
"""
from pathlib import Path
import argparse,copy,datetime,hashlib,importlib.util,json,shlex,sys,os

B=Path('/Volumes/Data/test/recover-before-fuse')
U=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030'
HERE=Path(__file__).resolve().parent
ENTRY='unit6_native_disk_independent_pipeline_task_once.py'
ENTRY_SHA='f50586f20c6ab11e834de2484df309309ef83991930c4b12a39daba4b3efd1a0'
PRODUCER_SHA='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
DISPATCH_SHA='287ad2f0fc08b56c0e118b132cf8d1b4c1710f1fe7691bf44613e78832e96e95'
TEMPLATE='9f665b4f06194d45a17f959ec2e494f7'
TEMPLATE_SHA='c019d283b9106e0918f61c5f5b6064b3ffd88298b6911a137e7d382f02fd8b3a'
API='http://10.100.35.118:8008';FILES='http://10.100.34.118:8081'
HOST_ROOT='/root/.clearml/cache/rbf-v2v-unit6-source-admission-20261102'
TASK_NAME='V2V unit6 native disk original six-check independent once 20261103'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def authority(g):
 assert g['approved'] is True and g['explicit_user_approval_reference']
 assert g['scope']=='V2V-unit6-native-disk-independent-API-publication-once'
 assert g['entry_sha256']==ENTRY_SHA and g['producer_bootstrap_sha256']==PRODUCER_SHA
 assert g['source_code_API']==API and g['artifact_files_host']==FILES
 assert type(g['maximum_tasks']) is int and g['maximum_tasks']==1
 assert g['uses_existing_independent_once_authorization'] is True
 assert g['additional_scientific_attempts_authorized'] is False
 assert g['automatic_retry'] is False and g['source_deletion_allowed'] is False
 assert g['semantic_ATOL_RTOL']==[1e-8,1e-8] and g['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert g['unit_index']==6 and g['events']==304 and g['factor_rows']==38754

def sources():
 assert sys.platform=='linux' and not sys.flags.optimize
 assert sha(HERE/ENTRY)==ENTRY_SHA and sha(U/'dispatch_unit6_once.py')==DISPATCH_SHA
 compile((HERE/ENTRY).read_bytes(),ENTRY,'exec')
 sys.path.insert(0,str(U))
 spec=importlib.util.spec_from_file_location('unchanged_unit6_independent_resource_control',U/'dispatch_unit6_once.py')
 old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 old.authority();old.original_predecessor();return old

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-check-only',action='store_true');ap.add_argument('--execute-authorized-once',action='store_true');ap.add_argument('--authorization',type=Path);a=ap.parse_args()
 old=sources()
 if a.source_check_only:
  assert not a.execute_authorized_once
  print(json.dumps(dict(original_authority_predecessor_and_sources_passed=True,Task_or_HTTP_contacted=False,independent_attempt_consumed=False)));return
 assert a.execute_authorized_once and a.authorization
 grant=json.loads(a.authorization.read_bytes());authority(grant)
 subpath=U/'unit6-submission.json'
 if not subpath.exists():print(json.dumps(dict(held_original_production_missing=True,Task_created=False)));return
 sub=json.loads(subpath.read_bytes());assert sub['unit_index']==6 and sub['source_sha256']==PRODUCER_SHA
 os.environ['CLEARML_FILES_HOST']=FILES
 from clearml import Task
 from clearml.backend_api.session import Session
 assert Session.get_api_server_host()==API and Session.get_files_server_host()==FILES
 def api(s,act,body):
  r=Session().send_request(s,act,json=body);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
 producer=Task.get_task(task_id=sub['task_id']);producer.reload()
 assert hashlib.sha256(producer.data.script.diff.encode()).hexdigest()==PRODUCER_SHA
 if str(producer.status)!='completed':
  print(json.dumps(dict(source_task=producer.id,status=str(producer.status),held_successful_original_production_required=True,Task_created=False,failed_assets_preserved=True)));return
 assert {'complete-unit-archive','complete-unit-seal'}<=set(producer.artifacts)
 assert not Task.get_tasks(project_name=producer.get_project_name(),task_name='^'+TASK_NAME+'$')
 observed=old.resources(api)
 parent=Task.get_task(task_id=TEMPLATE);parent.reload();assert str(parent.status)=='completed'
 assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest()==TEMPLATE_SHA
 container=copy.deepcopy(parent.data.to_dict()['container']);args=shlex.split(container.get('arguments',''))
 assert args[-2:]==['-v',HOST_ROOT+':'+str(B)]
 alias=HOST_ROOT+'/project-alias:/Users/lbin/transvision:ro';assert alias not in args
 container['arguments']=shlex.join(args+['-v',alias])
 output=HERE/'native-independent-dispatch-once-20261103';output.mkdir(exist_ok=False)
 state=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='create_requested',task_id=None,source_task=producer.id,entry_sha256=ENTRY_SHA,authorization_sha256=sha(a.authorization),automatic_retry=False,existing_independent_once_authorization_reused=True,additional_scientific_attempts=False,exact_output_capacity_not_yet_measured=True,whole81_accepted=False,resources=observed)
 record=output/'submission.json'
 def update():
  p=record.with_suffix('.tmp');p.write_text(json.dumps(state,indent=2)+'\n');p.replace(record)
 update()
 try:
  task=Task.clone(source_task=parent,name=TASK_NAME);state.update(task_id=task.id,stage='created');update()
  source=(HERE/ENTRY).read_text();script=copy.deepcopy(parent.data.script.to_dict());script.update(repository='',entry_point=ENTRY,working_dir='.',diff=source)
  api('tasks','edit',dict(task=task.id,script=script,container=container))
  task.set_parameters({'General/producer_submission_json':json.dumps(sub,sort_keys=True)});task.output_uri=FILES;task.set_tags(['V2V','unit6','native-disk-independent','original-six-checks','existing-once-authorization','no-teacher-mutation']);task.reload()
  assert task.data.script.diff==source and task.data.to_dict()['container']==container
  assert json.loads(task.get_parameters()['General/producer_submission_json'])==sub and task.output_uri==FILES
  producer.reload();assert str(producer.status)=='completed' and hashlib.sha256(producer.data.script.diff.encode()).hexdigest()==PRODUCER_SHA
  state['resources']=old.resources(api);state.update(stage='enqueue_requested');update()
  Task.enqueue(task,queue_id=old.QUEUE);task.reload();state.update(stage='submitted',status=str(task.status));update();print(json.dumps(state))
 except BaseException:
  state['failure_preserved_no_retry']=True;update();raise
if __name__=='__main__':main()
