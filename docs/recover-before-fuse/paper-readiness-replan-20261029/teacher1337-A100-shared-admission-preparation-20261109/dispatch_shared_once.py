"""One explicit new Task publication and shared-source preflight; no sequence execution."""
from pathlib import Path
import argparse,json,hashlib,datetime,importlib.util,os,sys
R=Path(__file__).resolve().parent
API="http://10.100.35.118:8008";DEST="http://10.100.34.118:8081"
SHA="e6c522d222551e2424dfaa56b700046f6a38a3a059e57b44cc1a33b823121bd5"
IMAGE="gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
def authority(g):
 assert g['approved'] is True and isinstance(g['actual_human_reply'],str) and g['actual_human_reply'].strip()
 assert g['scope']=='teacher1337-A100-original-shared-source-preflight-once'
 assert g['entry_SHA256']==SHA and g['entry_bytes']==14019 and g['API']==API and g['destination']==DEST
 assert type(g['attempts']) is int and g['attempts']==1 and g['automatic_retry'] is False
 assert g['scientific_execution'] is False and g['preserve_1120094'] is True
 assert g['common_publication_Task']=='49fcf6f38b0b4377a11992d7efcd3a7f' and g['cache_Task']=='5a76cc027970456f8e3b025dbc6d0e9b'
 assert g['original_oracle_import_and_cache_constructor_allowed'] is True
 return True
def gate_module():
 p=Path('/home/lbin/rbf-teacher1337-four-A100-route-preparation-20261109/dispatch_once.py')
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='add6d203d69efd4417946ccfbc8288c672163692a4ba4b30037d8adde3e64256'
 s=importlib.util.spec_from_file_location('original_A100_resource_scheduler',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 assert sys.platform=='linux' and not sys.flags.optimize
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);a=ap.parse_args();g=json.loads(a.authorization.read_bytes());authority(g)
 raw=(R/'shared_source_admission.py').read_bytes();assert len(raw)==14019 and hashlib.sha256(raw).hexdigest()==SHA
 os.environ['CLEARML_API_HOST']=API;os.environ['CLEARML_FILES_HOST']=DEST
 from clearml import Task
 from clearml.backend_api.session import Session
 m=gate_module();s=Session()
 def fresh():return m.gate(m.api(s,'workers','get_all',{})['workers'],m.api(s,'queues','get_all',{})['queues'],datetime.datetime.now(datetime.timezone.utc))
 candidates=fresh();state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'create_requested','candidates':candidates,'entry_SHA256':SHA,'task_id':None,'automatic_retry':False,'scientific_execution':False}
 p=R/'attempt.json'
 with p.open('x') as f:json.dump(state,f,indent=2)
 def save():p.write_text(json.dumps(state,indent=2)+'\n')
 try:
  t=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher1337 A100 shared original source admission once 20261109',task_type=Task.TaskTypes.testing,detect_repository=False)
  state['task_id']=t.id;save()
  script=dict(repository='',entry_point='shared_source_admission.py',working_dir='.',diff=raw.decode(),requirements={'pip':'clearml==2.1.5'},binary='python')
  container=dict(image=IMAGE,arguments='-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility',setup_shell_script='')
  m.api(s,'tasks','edit',dict(task=t.id,script=script,container=container));t.output_uri=DEST;t.reload();assert t.data.script.diff==raw.decode() and t.data.to_dict()['container']==container
  fresh();state['stage']='enqueue_requested';save();Task.enqueue(t,queue_id=m.QUEUE);t.reload();state.update(stage='submitted',status=str(t.status));save();print(json.dumps(state))
 except BaseException as e:state.update(stage='failed_preserve_no_retry',error_type=type(e).__name__,error=str(e));save();raise
if __name__=='__main__':main()
