from pathlib import Path
import json,hashlib,datetime,contextlib,io
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
SUPPORT=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026')
QUEUE='9f096a047a6c426fae3650186aebd8ff'
WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
def api(s,a,p):
  r=Session().send_request(s,a,json=p);r.raise_for_status();return r.json()['data']

def resources():
  ws=api('workers','get_all',{})['workers'];now=datetime.datetime.now(datetime.timezone.utc);selected=[w for w in ws if w['id'].startswith('ubuntu26-2:gpu')]
  assert {w['id'] for w in selected}=={WORKER,'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
  assert all(not w.get('task') and 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<90 for w in selected)
  assert [w['id'] for w in ws if any(q['id']==QUEUE for q in w.get('queues',[]))]==[WORKER]
  qs=api('queues','get_all',{'id':[QUEUE,'fba9d89ec29e485a9f35df12dd7639ad']})['queues'];assert len(qs)==2 and all(not q.get('entries') for q in qs)
  return {'at':now.isoformat(),'workers_idle':[w['id'] for w in selected]}

def save():f.write_text(json.dumps(state,indent=2))

def main():
 assert not __import__('sys').flags.optimize
 record=P/'unit5-resource-probe-submission.json'
 assert not record.exists(), 'Existing submission must be inspected; never duplicate or automatically retry'
 previous=Task.get_task(task_id='b71c2e8c7e6b49019936768ac07d452d');previous.reload()
 assert str(previous.status)=='completed'
 predecessor=Path('/Volumes/Data/test/recover-before-fuse/V2V-first-five-complete-case-readback-20261027T2158/five-complete-cases-terminal-readback.json')
 assert hashlib.sha256(predecessor.read_bytes()).hexdigest()=='51e7e94db7b6d21af0503706d8213472efb4940e3f04c8969d0b5407a3c4d097'
 receipt=json.loads(predecessor.read_bytes())
 assert receipt['counts']['cases']==5 and receipt['observed_pipeline_exit_code']==0
 assert receipt['strict_case_join']['counts']['cases']==5
 source=(SUPPORT/'resource-probe.py').read_text();pin=hashlib.sha256(source.encode()).hexdigest()
 assert pin=='014b5bda619df60b9448f3a640680b384f5d47fdcc84ca14e3a196473b67a968'
 compile(source,'resource-probe.py','exec')
 template=Task.get_task(task_id='7e9218e1a5314dbeaa50dcee685f6fd1');template.reload()
 assert str(template.status)=='completed' and hashlib.sha256(template.data.script.diff.encode()).hexdigest()==pin
 name='V2V unit5 qualified-overlay fresh resource probe ubuntu26-2 20261027'
 assert not Task.get_tasks(project_name=template.get_project_name(),task_name='^'+name+'$')
 state={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'create_requested','source_sha256':pin,'scope':'fresh readonly resource evidence for original next V2V unit5; no model','teacher_modified':False,'automatic_retry':False,'resources':resources()}
 with record.open('x') as f:json.dump(state,f,indent=2)
 def save():record.write_text(json.dumps(state,indent=2))
 task=Task.clone(source_task=template,name=name);state.update(task_id=task.id,status='created');save()
 task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==pin
 assert task.data.to_dict()['container']==template.data.to_dict()['container']
 state['resources']=resources();state['status']='enqueue_requested';save()
 Task.enqueue(task,queue_id=QUEUE);task.reload();state['status']=str(task.status);save();return state
if __name__=='__main__':
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):result=main()
 print(json.dumps(result))
