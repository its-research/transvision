"""Prepare/read only by default with --preflight-only; actual mutation needs new exact human grant."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,tarfile
P=Path(__file__).resolve().parent;ROOT=P.parent;HOST='http://10.100.34.118:8081';QUEUE='a42b106a00ce4ac09a42454df7541e89'
BOOT_SHA='611806b3f9566c088bbe7dc1d16787ff3cb4eecf01fc6b95060c875cfad03685';OVERLAY_SHA='9d32aa0b5cb45f41b874820cc7fc5526187c719f48ccb608ea86f7f588179c49';OVERLAY_BYTES=1687784
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
MAP_SHA='4c3ed16f79faae3a1b842d0a7b7f31bb9610be522600e3b440cfa6afa2faed14'
R=ROOT.parent/'relative-tolerance-contract-v2/3090-route'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def save(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def preflight():
 source=(P/'bootstrap_linux_load_only.py').read_text();assert hashlib.sha256(source.encode()).hexdigest()==BOOT_SHA
 package=ROOT/'local-overlay-package-v1/full46-verifier-overlay.tar.gz';assert package.stat().st_size==OVERLAY_BYTES and sha(package)==OVERLAY_SHA
 with tarfile.open(package) as t:
  members=t.getmembers();assert len(members)==10 and len({m.name for m in members})==10 and all(m.isfile() and Path(m.name).name==m.name and m.name not in ('','.','..') for m in members)
  inventory=json.loads(t.extractfile('overlay-transport-manifest.json').read());assert len(inventory['input_files'])==9
  for name,pin in inventory['input_files'].items():
   b=t.extractfile(name).read();assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256']
 proof_path=Path('/Volumes/Data/test/recover-before-fuse/teacher-cache-control-3090-full-readback-20261027T1034/complete-control-readback.json');assert sha(proof_path)=='574831631f21fdf982548d4103053d9ea18e5e6474770142ec480af77507aea3';proof=json.loads(proof_path.read_bytes());assert proof['control_qualified'] and proof['all_registered_artifact_SHA_read_back']
 for row in proof['artifacts'].values():assert sha(Path(row['path']))==row['sha256']
 assert sha(R/'bound-full8-reference-and-current4-physical-map.json')==MAP_SHA
 return source,package,proof

def worker_fresh(row,now):
 try:
  stamp=datetime.datetime.fromisoformat(row['last_report_time'].replace('Z','+00:00'))
  if stamp.tzinfo is None:return False
  age=(now-stamp).total_seconds()
  return -30<=age<=180
 except (KeyError,ValueError,TypeError,AttributeError):return False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--authorization',type=Path);a=ap.parse_args();assert not __import__('sys').flags.optimize
 source,package,proof=preflight()
 if a.preflight_only:
  print(json.dumps({'offline_preflight_passed':True,'package_bytes':OVERLAY_BYTES,'package_members':10,'prefix_control_full_readback_bound':True,'ClearML_contacted':False,'publication_or_execution_authorized':False}));return
 assert a.authorization and os.environ.get('CLEARML_FILES_HOST')==HOST
 auth=json.loads(a.authorization.read_bytes());assert auth['approved'] is True and auth['scope']=='publish_overlay_and_one_Linux_source_load_only' and auth['execution_count']==1
 assert auth['overlay_sha256']==OVERLAY_SHA and auth['bootstrap_sha256']==BOOT_SHA and auth['destination']==HOST
 assert auth['direct_human_reply'] and auth['human_reply_event_id']
 assert auth['direct_human_reply'] in ('批准发布并做一次Linux加载准入','批准本次覆盖包发布、SHA读回并执行一次Linux加载准入')
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 registered=Task.get_task(task_id=proof['task_id']);registered.reload();assert str(registered.status)=='completed'
 for name,row in proof['artifacts'].items():assert registered.artifacts[name].hash==row['sha256'] and registered.artifacts[name].size==row['bytes']
 s=Session();physical=json.loads((R/'bound-full8-reference-and-current4-physical-map.json').read_bytes());mapping={k:set(v) for k,v in physical['worker_UUID_map'].items()}
 allowed=('10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7')
 def free():
  workers=s.send_request('workers','get_all',json={}).json()['data']['workers'];by={w['id']:w for w in workers};groups=[]
  if any(w.get('task') and w['id'].startswith('10.100.34.27-3090:') and w['id'] not in mapping for w in workers):return []
  for name in allowed:
   if name not in by or by[name].get('task') or not worker_fresh(by[name],datetime.datetime.now(datetime.timezone.utc)):continue
   if any(w.get('task') and mapping.get(w['id'],set())&mapping[name] for w in workers):continue
   groups.append(name)
  queues=s.send_request('queues','get_all',json={}).json()['data']['queues'];q=next(q for q in queues if q['id']==QUEUE)
  return groups if isinstance(q.get('entries'),list) and not q['entries'] else []
 state_path=P/'publication-and-submission.json'
 if state_path.exists():
  state=json.loads(state_path.read_bytes())
  assert state['stage'] in ('publication_full_readback_passed','execution_created_hold') and not state['execution_count_consumed']
  assert state['authorization_sha256']==sha(a.authorization) and state['overlay_sha256']==OVERLAY_SHA and state['bootstrap_sha256']==BOOT_SHA
  registry=Task.get_task(task_id=state['publication_task_id']);registry.reload();asset=registry.artifacts['full46-verifier-overlay']
  assert asset.hash==OVERLAY_SHA and asset.size==OVERLAY_BYTES and asset.url==state['url']
  dest=Path(state['readback_path']);assert dest.stat().st_size==OVERLAY_BYTES and sha(dest)==OVERLAY_SHA
 else:
  state={'at':datetime.datetime.now().astimezone().isoformat(),'stage':'publication_requested','authorization_sha256':sha(a.authorization),'overlay_sha256':OVERLAY_SHA,'bootstrap_sha256':BOOT_SHA,'automatic_retry':False,'teacher_modified':False,'execution_count_consumed':False}
  with state_path.open('x') as f:json.dump(state,f,indent=2);f.write('\n')
  registry=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher full46 verifier overlay authorized publication',task_type=Task.TaskTypes.data_processing,detect_repository=False)
  state.update(publication_task_id=registry.id,stage='publication_registry_created');save(state_path,state)
  registry.upload_artifact('full46-verifier-overlay',artifact_object=str(package),wait_on_upload=True);registry.reload();asset=registry.artifacts['full46-verifier-overlay'];assert asset.hash==OVERLAY_SHA and asset.size==OVERLAY_BYTES and asset.url.startswith(HOST+'/')
  state.update(stage='publication_uploaded',url=asset.url);save(state_path,state)
  dest=P/'published-overlay-full-readback.tar.gz';n=0;h=hashlib.sha256()
  with requests.get(asset.url,headers=s.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with dest.open('xb') as f:
    for b in iter(lambda:response.raw.read(1024**2),b''):
     n+=len(b);assert n<=OVERLAY_BYTES;h.update(b);f.write(b)
  assert n==OVERLAY_BYTES and h.hexdigest()==OVERLAY_SHA and sha(dest)==OVERLAY_SHA
  with tarfile.open(dest) as t:
   manifest=json.loads(t.extractfile('overlay-transport-manifest.json').read())
   for name,pin in manifest['input_files'].items():
    raw=t.extractfile(name).read();assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
  state.update(stage='publication_full_readback_passed',readback_path=str(dest));save(state_path,state)
 if not free():print(json.dumps({'published_full_readback':True,'submitted':False,'reason':'resource_changed_before_task_creation'}));return
 if state.get('execution_task_id'):
  task=Task.get_task(task_id=state['execution_task_id']);task.reload();assert str(task.status)=='created'
 else:
  state['stage']='execution_task_create_requested';save(state_path,state)
  task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher candidate full46 Linux source load only',task_type=Task.TaskTypes.testing,packages=['clearml==2.1.2'],docker=IMAGE,add_task_init_call=False,detect_repository=False)
  state.update(stage='execution_created_hold',execution_task_id=task.id);save(state_path,state)
 task.set_script(diff=source,entry_point='bootstrap_linux_load_only.py',working_dir='.',binary='python');raw=canonical(auth)
 task.set_parameters({'General/overlay_url':asset.url,'General/human_authorization_json':raw,'General/human_authorization_sha256':hashlib.sha256(raw.encode()).hexdigest()});task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOT_SHA
 if not free():print(json.dumps({'created_task':task.id,'submitted':False,'reason':'resource_changed_before_enqueue'}));return
 state.update(stage='enqueue_requested',execution_count_consumed=True,queue_id=QUEUE);save(state_path,state);Task.enqueue(task,queue_id=QUEUE);task.reload();state.update(stage='submitted',execution_status=str(task.status));save(state_path,state)
 print(json.dumps({'task_id':task.id,'status':str(task.status),'publication_full_SHA_readback':True,'submitted':True,'full46_numerical_execution':False,'teacher_modified':False}))
if __name__=='__main__':main()
