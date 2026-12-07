"""Linux SDK control candidate; explicit new script/measurement grant required.

Does not run the original producer, independent oracle or a model. It only
dispatches the separately approved input supplement and original resource probe.
"""
from pathlib import Path
import argparse,copy,datetime,hashlib,importlib.util,json,shlex,sys,os

B=Path('/Volumes/Data/test/recover-before-fuse')
U=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030'
HERE=Path(__file__).resolve().parent
ENTRY='supplement_complete_inputs_and_original_probe_once.py'
ENTRY_SHA='8aecfecc56fdb61e8c396243293ac860372ce2113d2e8d63a0ec857d920bd520'
DELTA_SHA='7f446a4de49fa1ba4b4aa438e04459cef9858ad3da0fcf84f61e7ae20260df49'
PROBE_SHA='2f4c9c52b6431386c5b3239de849b54d7a58aef3ba9ed88d1f707510fa4c1342'
API='http://10.100.35.118:8008';FILES='http://10.100.34.118:8081'
TEMPLATE='9f665b4f06194d45a17f959ec2e494f7'
TEMPLATE_SHA='c019d283b9106e0918f61c5f5b6064b3ffd88298b6911a137e7d382f02fd8b3a'
DISPATCH_SHA='287ad2f0fc08b56c0e118b132cf8d1b4c1710f1fe7691bf44613e78832e96e95'
HOST_ROOT='/root/.clearml/cache/rbf-v2v-unit6-source-admission-20261102'
TASK_NAME='V2V unit6 original input supplement and final resource probe once 20261103'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as s:json.dump(v,s,indent=2,allow_nan=False);s.write('\n')

def authority(g):
 assert g['approved'] is True and g['explicit_user_approval_reference']
 assert g['scope']=='V2V-unit6-full-input-supplement-and-final-original-probe-once'
 assert g['source_sha256']==ENTRY_SHA and g['original_probe_sha256']==PROBE_SHA
 assert g['delta_sha256']==DELTA_SHA and g['delta_bytes']==9072640
 assert g['source_code_API']==API and g['artifact_files_host']==FILES
 assert type(g['attempts']) is int and g['attempts']==1 and g['automatic_retry'] is False
 assert g['original_probe_records_or_maximum_attempts_modified'] is False
 assert g['production_or_independent_attempt_consumed'] is False
 assert Path(g['resource_readback_output']).is_absolute()

def source_checks():
 assert sys.platform=='linux' and not sys.flags.optimize
 assert sha(HERE/ENTRY)==ENTRY_SHA and sha(U/'dispatch_unit6_once.py')==DISPATCH_SHA
 compile((HERE/ENTRY).read_bytes(),ENTRY,'exec')
 sys.path.insert(0,str(U))
 spec=importlib.util.spec_from_file_location('original_unit6_resources_only',U/'dispatch_unit6_once.py')
 old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 old.authority();old.original_predecessor()
 return old

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source-check-only',action='store_true');ap.add_argument('--execute-authorized-once',action='store_true');ap.add_argument('--authorization',type=Path);ap.add_argument('--publication-record',type=Path);a=ap.parse_args()
 old=source_checks()
 if a.source_check_only:
  assert not a.execute_authorized_once
  print(json.dumps(dict(source_pins_and_predecessor_passed=True,Task_or_HTTP_contacted=False,authorization_consumed=False)));return
 assert a.execute_authorized_once and a.authorization and a.publication_record
 grant=json.loads(a.authorization.read_bytes());authority(grant)
 pub=json.loads(a.publication_record.read_bytes())
 assert pub['status']=='completed' and pub['bytes']==9072640 and pub['sha256']==DELTA_SHA
 assert pub['remote_readback']['complete_HTTP_SHA_readback_passed'] is True
 os.environ['CLEARML_FILES_HOST']=FILES
 from clearml import Task
 from clearml.backend_api.session import Session
 assert Session.get_api_server_host()==API and Session.get_files_server_host()==FILES
 def api(s,act,body):
  r=Session().send_request(s,act,json=body);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']
 publication=Task.get_task(task_id=pub['task_id']);publication.reload();assert str(publication.status)=='completed'
 asset=publication.artifacts['full-execution-dependency-delta']
 assert asset.size==9072640 and asset.hash==DELTA_SHA and asset.url==pub['remote_readback']['url']
 assert asset.url.startswith(FILES+'/')
 parent=Task.get_task(task_id=TEMPLATE);parent.reload();assert str(parent.status)=='completed'
 assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest()==TEMPLATE_SHA
 container=copy.deepcopy(parent.data.to_dict()['container'])
 args=shlex.split(container.get('arguments',''))
 assert ['-v',HOST_ROOT+':'+str(B)]==args[-2:]
 alias=HOST_ROOT+'/project-alias:/Users/lbin/transvision:ro'
 assert alias not in args
 container['arguments']=shlex.join(args+['-v',alias])
 observed=old.resources(api)
 assert not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+TASK_NAME+'$')
 output=HERE/'supplement-dispatch-once-20261103';output.mkdir(exist_ok=False)
 state=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage='create_requested',task_id=None,source_sha256=ENTRY_SHA,delta_publication_task=publication.id,source_code_API=API,artifact_files_host=FILES,authorization_sha256=sha(a.authorization),automatic_retry=False,production_or_independent_attempt_consumed=False,resources=observed)
 record=output/'submission.json'
 def update():
  p=record.with_suffix('.tmp');p.write_text(json.dumps(state,indent=2)+'\n');p.replace(record)
 update()
 try:
  task=Task.clone(source_task=parent,name=TASK_NAME);state.update(task_id=task.id,stage='created');update()
  derived=dict(grant,task_id=task.id);save(output/'executed-measurement-authority.json',derived)
  source=(HERE/ENTRY).read_text();script=copy.deepcopy(parent.data.script.to_dict());script.update(repository='',entry_point=ENTRY,working_dir='.',diff=source)
  api('tasks','edit',dict(task=task.id,script=script,container=container))
  task.set_parameters({'General/delta_publication_task':publication.id});task.output_uri=FILES;task.set_tags(['V2V','unit6','source-input-supplement','original-resource-probe','one-shot','no-model-or-event-math']);task.reload()
  assert task.data.script.diff==source and task.data.to_dict()['container']==container
  assert task.get_parameters()['General/delta_publication_task']==publication.id and task.output_uri==FILES
  state['resources']=old.resources(api);state.update(stage='enqueue_requested');update()
  Task.enqueue(task,queue_id=old.QUEUE);task.reload();state.update(stage='full-input-supplement-and-original-resource-probe',status=str(task.status));update();print(json.dumps(state))
 except BaseException:
  state['failure_preserved_no_retry']=True;update();raise
if __name__=='__main__':main()
