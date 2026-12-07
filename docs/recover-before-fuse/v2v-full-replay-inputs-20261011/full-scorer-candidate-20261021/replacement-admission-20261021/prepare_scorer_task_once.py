"""Prepare and byte-readback one authorized scorer task; never enqueue it."""
import datetime,fcntl,hashlib,json,re
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session
from build_submission_request import verify_lineage,digest
HERE=Path(__file__).resolve().parent
NAME='V2V2027 full5979 official-test CUDA scorer four-A100 20261021'
RECORD=HERE/'full-scorer-submission.json'

def main():
 verify_lineage();prepared=json.loads((HERE/'prepared-submission.json').read_text())
 for k,p in prepared['upload_files'].items():
  assert Path(p).stat().st_size==prepared['input_assets'][k]['bytes'] and digest(p)==prepared['input_assets'][k]['sha256']
 source=Path(prepared['bootstrap_path']).read_text();assert hashlib.sha256(source.encode()).hexdigest()==prepared['recipe']['bootstrap_sha256']
 parent=Task.get_task(task_id='644720b18626441f8949838e9c9729a9');assert str(parent.status)=='completed';s=Session()
 with (HERE/'full-scorer-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not RECORD.exists()
  assert not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+re.escape(NAME)+'$')
  state=dict(task_id=None,status='create_requested',created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope=prepared['scope'],recipe=prepared['recipe'],expected_worker=prepared['expected_worker'],predecessor_task=prepared['predecessor_task'],teacher_modified=False,production_modified=False,automatic_retry=False,enqueue_performed=False,authority='User: continuous checking, proceed to qualified subsequent tasks after independent acceptance; fourA100 route retained',uploaded_readback={})
  def save():RECORD.write_text(json.dumps(state,indent=2)+'\n')
  save();t=Task.clone(source_task=parent,name=NAME);state.update(task_id=t.id,status='created');save()
  script=parent.data.script.to_dict();script.update(repository='',entry_point='bootstrap_complete_scorer.py',working_dir='.',diff=source)
  r=s.send_request('tasks','edit',json={'task':t.id,'script':script});r.raise_for_status();assert r.json()['meta']['result_code']==200
  t.set_parameters({'General/recipe':json.dumps(prepared['recipe'],sort_keys=True)});t.set_tags(['full5979-scorer','A100-GPU4-7','no-teacher-mutation','no-automatic-retry'])
  for key,path in prepared['upload_files'].items():
   assert t.upload_artifact(key,artifact_object=Path(path),wait_on_upload=True)
   t.reload();a=t.artifacts[key];spec=prepared['input_assets'][key];assert a.hash==spec['sha256'] and a.size==spec['bytes']
   assert a.url.startswith(('http://10.100.34.118:8081/','http://10.100.35.118:8081/'))
   h=hashlib.sha256();size=0
   with requests.get(a.url,headers={**s.add_auth_headers({}),'Accept-Encoding':'identity'},stream=True,timeout=(15,120),allow_redirects=False) as q:
    q.raise_for_status();assert q.status_code==200 and q.headers.get('Content-Encoding','identity')=='identity'
    for chunk in q.iter_content(1024**2):h.update(chunk);size+=len(chunk)
   assert size==spec['bytes'] and h.hexdigest()==spec['sha256'];state['uploaded_readback'][key]=spec;save()
  t.reload();assert t.data.script.diff==source and t.data.to_dict()['container']==parent.data.to_dict()['container'];state['status']=str(t.status);state['all_inputs_uploaded_and_read_back']=True;save();print(json.dumps({'task_id':t.id,'status':str(t.status),'all_inputs_uploaded_and_read_back':True,'enqueue_performed':False}))
if __name__=='__main__':main()
