"""Publish/dispatch exactly one specifically approved metadata-only probe.
This file does nothing on import; no old diagnostic grant is accepted.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,importlib.util
HERE=Path(__file__).resolve().parent
API_HOST='http://10.100.35.118:8008'
FILES_HOST='http://10.100.34.118:8081'
QUEUE='a42b106a00ce4ac09a42454df7541e89'
NAME='teacher3407-current-target-cgroup-readonly-controller-mount-routing-once-20261030'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_probe():
 spec=importlib.util.spec_from_file_location('bound_readonly_probe',HERE/'probe.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def select_queue(workers,target_id,now):
 probe=load_probe();assert target_id==probe.TARGET
 by_id={w['id']:w for w in workers};whole='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
 assert by_id[whole].get('task',{}).get('id')==target_id
 for w in workers:
  if w['id'].startswith('10.100.34.27-3090:gpu') and w['id']!=whole:assert not w.get('task')
 free=[]
 for worker in probe.WORKERS:
  w=by_id.get(worker)
  if w is None or w.get('task'):continue
  stamp=w['last_activity_time']
  if not isinstance(stamp,datetime.datetime):stamp=datetime.datetime.fromisoformat(str(stamp).replace('Z','+00:00'))
  if not 0<=(now-stamp).total_seconds()<90:continue
  if any(q['id']==QUEUE and q['name']=='GPU4-3090' and q.get('num_tasks',0)==0 for q in w.get('queues',[])):free.append(worker)
 assert free,'No fresh free eligible four-card worker'
 consumers={w['id'] for w in workers if any(q['id']==QUEUE for q in w.get('queues',[]))}
 assert consumers and consumers<=probe.WORKERS,'Shared queue may dispatch to another host'
 return QUEUE

def validate_authorization(a,probe):
 probe.validate_grant(a,sha(HERE/'probe.py'))
 assert a['dispatcher_SHA']==sha(Path(__file__)) and a['api_host']==API_HOST and a['files_host']==FILES_HOST
 assert a['create_count']==a['enqueue_count']==1

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);args=ap.parse_args()
 assert sha(args.authorization)==args.authorization_sha256
 a=json.loads(args.authorization.read_bytes());probe=load_probe();validate_authorization(a,probe)
 assert not (HERE/'dispatch-request.json').exists() and not (HERE/'submission.json').exists(),'Inspect existing attempt; never duplicate'
 from clearml import Task
 from clearml.backend_api.session import Session
 from clearml.backend_api.session.client import APIClient
 assert Session.get_api_server_host()==API_HOST
 api=APIClient()
 def fresh():
  target=Task.get_task(task_id=probe.TARGET);target.reload();assert str(target.status)=='in_progress'
  assert hashlib.sha256(target.data.script.diff.encode()).hexdigest()==probe.TARGET_SOURCE
  r=api.workers.get_all(last_seen=90).response;ws=[w.to_dict() for w in (r if isinstance(r,list) else r.workers)]
  return select_queue(ws,probe.TARGET,datetime.datetime.now(datetime.timezone.utc))
 queue=fresh()
 assert not Task.get_tasks(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='^'+NAME+'$'),'Existing scoped diagnostic Task; inspect it'
 with (HERE/'dispatch-request.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),probe_SHA=sha(HERE/'probe.py'),authorization_SHA=args.authorization_sha256,automatic_retry=False),f,indent=2)
 task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name=NAME,task_type=Task.TaskTypes.testing,binary='python')
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,scope='metadata only; explicit CPU physical-overlap exception',queue_id=queue,status='created',probe_SHA=sha(HERE/'probe.py'),authorization_SHA=args.authorization_sha256,automatic_retry=False,target_task_changes=0)
 def save():(HERE/'submission.json').write_text(json.dumps(record,indent=2)+'\n')
 save();task.output_uri=FILES_HOST
 source=(HERE/'probe.py').read_text();task.set_script(repository='',branch='',commit='',working_dir='.',entry_point='probe.py',diff=source)
 task.set_packages(['clearml==2.1.2'])
 task.set_base_docker(probe.IMAGE,docker_arguments='--pid=host --cgroupns=host --cap-drop=ALL --cap-add=DAC_OVERRIDE --security-opt=no-new-privileges --shm-size 16g -e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST='+FILES_HOST)
 canonical=json.dumps(a,sort_keys=True,separators=(',',':'));task.set_parameters({'authorization_json':canonical,'authorization_SHA':hashlib.sha256(canonical.encode()).hexdigest(),'metadata_only':True})
 task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==record['probe_SHA']
 assert task.data.to_dict()['container']['image']==probe.IMAGE
 fresh();record['status']='enqueue_requested';save();Task.enqueue(task,queue_id=queue)
 task.reload();record['status']=str(task.status);record['source_API_readback_SHA_passed']=True;save();print(json.dumps(record))
if __name__=='__main__':main()
