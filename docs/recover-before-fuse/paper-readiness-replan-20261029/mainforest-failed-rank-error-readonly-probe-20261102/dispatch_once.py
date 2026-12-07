"""One specifically authorized exact-task CPU/file-only diagnostic, never a replay retry."""
from pathlib import Path
import argparse,datetime,fcntl,json,subprocess,shlex
from clearml import Task
from clearml.backend_api.session import Session
H=Path(__file__).absolute().parent
TARGET='6291e52825e245a08c9a113fd80d1707';WORKER='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7';QUEUE='b4848a934ecc4aa6b48a80e6fc8ec602'
SOURCE_SHA='c652f5aaeaa2bc4d4498bc5e9bfec9d0a272e945a0c4802950423b3af1c8a552'

def authority(g):
 assert g['approved'] is True and g['scope']=='mainforest6291_failed_rank_error_CPU_readonly_once'
 assert g['target_task']==TARGET and g['source_SHA256']==SOURCE_SHA and g['source_bytes']==5675
 assert type(g['maximum_attempts']) is int and g['maximum_attempts']==1 and g['automatic_retry'] is False
 assert g['publish_script_API']=='http://10.100.35.118:8008' and g['result_destination']=='http://10.100.34.118:8081'
 assert g['CPU_only_physical_overlap_exception'] is True and g['GPU_calls_allowed'] is False
 assert g['failed_rank_stderr_contents_allowed'] is True and g['failed_ranks']==[1,3,4] and g['maximum_stderr_bytes_per_rank']==16384
 assert g['host_PID_or_process_memory_read_allowed'] is False and g['database_or_model_body_read_allowed'] is False

def gate(workers,queue,now):
 selected=[w for w in workers if w['id']==WORKER];assert len(selected)==1
 w=selected[0];assert not w.get('task')
 stamp=datetime.datetime.fromisoformat(w['last_activity_time'].replace('Z','+00:00'));assert stamp.tzinfo and 0<=(now-stamp).total_seconds()<=180
 consumers={w['id'] for w in workers if any(q.get('id')==QUEUE for q in w.get('queues',[]))}
 assert consumers=={WORKER} and not queue.get('entries')

def sha_on112(raw):
 code='import sys,hashlib;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=raw,capture_output=True,timeout=30)
 assert r.returncode==0,r.stderr
 return r.stdout.decode().strip()

def api(s,a,p):
 r=Session().send_request(s,a,json=p);r.raise_for_status();j=r.json();assert j['meta']['result_code']==200;return j['data']

def main():
 p=argparse.ArgumentParser();p.add_argument('--authorization',type=Path,required=True);a=p.parse_args();assert not __import__('sys').flags.optimize
 g=json.loads(a.authorization.read_bytes());authority(g)
 raw=(H/'probe.py').read_bytes();assert len(raw)==5675 and sha_on112(raw)==SOURCE_SHA
 t=Task.get_task(task_id=TARGET);t.reload();assert str(t.status)=='in_progress' and t.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
 assert sha_on112(t.data.script.diff.encode())=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'
 now=datetime.datetime.now(datetime.timezone.utc)
 try:gate(api('workers','get_all',{})['workers'],api('queues','get_by_id',{'queue':QUEUE})['queue'],now)
 except AssertionError:
  print(json.dumps(dict(held=True,reason='diagnostic worker or queue admission',attempt_consumed=False)));return
 with (H/'once.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);record=H/'attempt.json';assert not record.exists(),'preserve original diagnostic attempt; never automatically retry'
  parent=Task.get_task(task_id='780b98fe452046249fdddcb33b3c7b7b');parent.reload();assert str(parent.status)=='completed'
  assert 'e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb' in json.dumps(parent.data.to_dict()['container'])
  state=dict(at=now.isoformat(),stage='create_requested',task_id=None,target_task=TARGET,source_SHA256=SOURCE_SHA,worker=WORKER,queue=QUEUE,automatic_retry=False,CPU_only_physical_overlap_explicitly_authorized=True)
  def save():record.write_text(json.dumps(state,indent=2)+'\n')
  save()
  try:
   task=Task.clone(source_task=parent,name='mainforest6291 failed ranks error CPU readonly once');state['task_id']=task.id;save()
   script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='readonly_progress.py',diff=raw.decode());api('tasks','edit',{'task':task.id,'script':script})
   task.set_parameters({'General/target_task':TARGET,'General/CPU_readonly_overlap_once':'yes'});task.output_uri='http://10.100.34.118:8081';task.set_tags(['read-only','CPU-no-GPU-calls','exact-mainforest6291-progress','one-shot-authorized']);task.reload()
   assert task.data.script.diff==raw.decode() and task.data.to_dict()['container']==parent.data.to_dict()['container']
   state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',status=str(task.status));save();print(json.dumps(state))
  except BaseException as e:state.update(stage='submission_error_preserve_same_attempt',error=repr(e));save();raise
if __name__=='__main__':main()
