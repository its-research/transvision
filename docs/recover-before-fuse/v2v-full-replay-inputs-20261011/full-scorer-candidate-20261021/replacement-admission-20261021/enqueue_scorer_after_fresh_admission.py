"""Enqueue the prepared scorer once, only with a <=90s physical observation."""
import datetime,fcntl,hashlib,json,re
from pathlib import Path
import requests
from clearml import Task
from clearml.backend_api.session import Session
from build_submission_request import build,verify_lineage,digest
from workload_admission import admit
HERE=Path(__file__).resolve().parent
QUEUE='9350f33af13a448da8339eb7bea52fdf'
NAME='V2V2027 full5979 official-test CUDA scorer four-A100 20261021'

def main():
 with (HERE/'full-scorer-dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify_lineage()
  record=HERE/'full-scorer-submission.json';state=json.loads(record.read_text());assert state['all_inputs_uploaded_and_read_back'] and not state['enqueue_performed'] and state['status']=='created'
  t=Task.get_task(task_id=state['task_id']);assert str(t.status)=='created'
  obsrecord=json.loads((HERE/'predispatch-observation-submission.json').read_text());obs=Task.get_task(task_id=obsrecord['task_id']);assert str(obs.status)=='completed'
  assert hashlib.sha256(obs.data.script.diff.encode()).hexdigest()==obsrecord['source_sha256']
  a=obs.artifacts['resource-observation'];assert a.url.startswith(('http://10.100.34.118:8081/','http://10.100.35.118:8081/'));s=Session()
  q=requests.get(a.url,headers={**s.add_auth_headers({}),'Accept-Encoding':'identity'},timeout=30,allow_redirects=False);q.raise_for_status();assert q.status_code==200 and len(q.content)==a.size and hashlib.sha256(q.content).hexdigest()==a.hash
  path=HERE/'predispatch-resource-readback.json';assert not path.exists();path.write_bytes(q.content)
  prepared=json.loads((HERE/'prepared-submission.json').read_text());plan=json.loads(Path(prepared['upload_files']['qualification-plan']).read_text())
  assert digest(prepared['bootstrap_path'])==prepared['recipe']['bootstrap_sha256']==hashlib.sha256(t.data.script.diff.encode()).hexdigest()
  assert json.loads(t.get_parameters()['General/recipe'])==prepared['recipe']
  for k,sp in prepared['input_assets'].items():assert t.artifacts[k].hash==sp['sha256'] and t.artifacts[k].size==sp['bytes']
  audit=Task.get_task(task_id=prepared['predecessor_task']);receipt=json.loads(Path(json.loads((HERE.parent/'replacement-predecessor-lineage-20261021.json').read_text())['terminal_readback']['path']).read_text())
  for k,sp in receipt['artifacts'].items():assert audit.artifacts[k].hash==sp['sha256'] and audit.artifacts[k].size==sp['bytes']
  existing=Task.get_tasks(project_name=t.get_project_name(),task_name='^'+re.escape(NAME)+'$');assert len(existing)==1 and existing[0].id==t.id
  authority=dict(scope=prepared['scope'],qualification_plan_sha256=prepared['recipe']['qualification_plan']['sha256'],execution_authorized=True,automatic_retry=False,basis='User: continuous checking then proceed to qualified subsequent tasks; fourA100 selected; completed independent full46 prerequisite verified')
  def check():
   r=s.send_request('workers','get_all',json={});r.raise_for_status();workers=r.json()['data']['workers'];now=datetime.datetime.now(datetime.timezone.utc)
   admission=admit(path,prepared,plan,now)
   result=build(prepared,plan,{'id':audit.id,'status':str(audit.status)},receipt,workers,[],admission,authority,now)
   r=s.send_request('queues','get_all',json={'id':[QUEUE]});r.raise_for_status();queues=r.json()['data']['queues'];assert len(queues)==1 and not queues[0].get('entries')
   return result
  request=check();(HERE/'approved-submission-request.json').write_text(json.dumps(request,indent=2)+'\n')
  check();state.update(status='enqueue_requested',enqueue_performed=True,enqueue_requested_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),resource_observation_task=obs.id)
  record.write_text(json.dumps(state,indent=2)+'\n');Task.enqueue(t,queue_id=QUEUE);t.reload();state['status']=str(t.status);record.write_text(json.dumps(state,indent=2)+'\n');print(json.dumps({'task_id':t.id,'status':str(t.status),'teacher_modified':False,'automatic_retry':False}))
if __name__=='__main__':main()
