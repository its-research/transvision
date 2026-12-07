"""Read-only registered-artifact and scroll-complete log snapshots.

No task stop/create/edit, no upload, no deletion, no claim about unregistered work.
This module performs network reads only when preserve() or its CLI is invoked.
"""
from pathlib import Path
from urllib.parse import urlsplit
import argparse,datetime,hashlib,json,os
BASE=Path('/Volumes/Data/test/recover-before-fuse')
FILES_HOST='http://10.100.34.118:8081'


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(4*1024**2),b''):h.update(chunk)
 return h.hexdigest()
def ref(path):
 path=Path(path).resolve();return dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
def verify_ref(value):
 assert set(value)>={'path','bytes','sha256'}
 assert ref(value['path'])=={k:value[k] for k in ('path','bytes','sha256')}
 return Path(value['path'])
def save(path,data):
 with Path(path).open('x') as f:
  json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def safe_url(url):
 value=urlsplit(url);assert value.scheme=='http' and value.netloc=='10.100.34.118:8081'
 assert not value.username and not value.password and not value.fragment
 return url

def scroll_logs(api,task_id,dest,batch_size=1000,max_pages=100000):
 """Use SDK events.get_task_events scroll, never the capped total as completion."""
 scroll=None;count=0;pages=0;previous_timestamp=None;page_fingerprints=set()
 with Path(dest).open('x') as stream:
  for _ in range(max_pages):
   args=dict(task=task_id,order='asc',batch_size=batch_size,event_type='log')
   if scroll is not None:args['scroll_id']=scroll
   result=api('events','get_task_events',args)
   events=result.get('events') or [];assert result.get('returned',len(events))==len(events)
   if not events:
    stream.flush();os.fsync(stream.fileno())
    return dict(events=count,pages=pages,scroll_exhausted=True,last_timestamp=previous_timestamp,
                total_cap_not_used=True,file=ref(dest))
   digest=hashlib.sha256(json.dumps(events,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
   assert digest not in page_fingerprints,'Repeated scroll page; complete logs not established'
   page_fingerprints.add(digest)
   for event in events:
    assert isinstance(event,dict) and event.get('type','log')=='log'
    stamp=event['timestamp'];assert previous_timestamp is None or stamp>=previous_timestamp
    previous_timestamp=stamp;stream.write(json.dumps(event,sort_keys=True,ensure_ascii=False)+'\n')
   count+=len(events);pages+=1
   scroll=result.get('scroll_id')
   if not scroll:
    assert len(events)<batch_size,'Full final page without scroll; logs incomplete'
    stream.flush();os.fsync(stream.fileno())
    return dict(events=count,pages=pages,scroll_exhausted=True,last_timestamp=previous_timestamp,
                total_cap_not_used=True,file=ref(dest))
 raise RuntimeError('Log page bound reached; do not stop predecessor')

def artifact_specs(task):
 result={}
 for name,artifact in sorted(task.artifacts.items()):
  assert name and name not in ('.','..') and Path(name).name==name and '/' not in name and '\\' not in name
  assert isinstance(artifact.size,int) and artifact.size>=0
  assert len(artifact.hash)==64 and all(c in '0123456789abcdef' for c in artifact.hash)
  result[name]=dict(url=safe_url(artifact.url),bytes=artifact.size,sha256=artifact.hash)
 return result

def fetch(session,spec,dest):
 import requests
 h=hashlib.sha256();count=0
 with requests.get(safe_url(spec['url']),headers=session.add_auth_headers({'Accept-Encoding':'identity'}),
                   stream=True,allow_redirects=False,timeout=(20,120)) as response:
  assert response.status_code==200;response.raw.decode_content=False
  with Path(dest).open('xb') as stream:
   for chunk in iter(lambda:response.raw.read(4*1024**2),b''):
    count+=len(chunk);assert count<=spec['bytes'];h.update(chunk);stream.write(chunk)
   stream.flush();os.fsync(stream.fileno())
 assert count==spec['bytes'] and h.hexdigest()==spec['sha256']
 result=ref(dest);assert result['bytes']==spec['bytes'] and result['sha256']==spec['sha256']
 return result

def validate_snapshot(path,task_id,required_phase=None):
 data=json.loads(Path(path).read_bytes())
 assert data['kind']=='clearml_registered_artifacts_and_complete_logs_readback_v1'
 assert data['task_id']==task_id and data['registered_evidence_preserved'] and data['logs']['scroll_exhausted']
 assert set(data['registered_specs'])==set(data['artifacts'])
 for name,value in data['artifacts'].items():
  expected=data['registered_specs'][name]
  assert value['bytes']==expected['bytes'] and value['sha256']==expected['sha256']
 assert not data['unregistered_workdir_fully_archived'] and not data['task_mutated']
 if required_phase:assert data['phase']==required_phase
 for value in [data['logs']['file'],data['task_metadata'],*data['artifacts'].values()]:verify_ref(value)
 return data

def preserve(task,api,session,output,phase,required_script_sha=None,required_image=None):
 output=Path(output).absolute();assert output.is_relative_to(BASE)
 assert not any(v.is_symlink() for v in (output,*output.parents))
 receipt=output/'snapshot-complete.json'
 if receipt.exists():return validate_snapshot(receipt,task.id,phase)
 output.mkdir(parents=True,exist_ok=False)
 task.reload();meta=task.data.to_dict();script=task.data.script.diff or ''
 image=(meta.get('container') or {}).get('image')
 if required_script_sha:assert hashlib.sha256(script.encode()).hexdigest()==required_script_sha
 if required_image:assert image==required_image
 initial=artifact_specs(task)
 safe_metadata={k:(str(meta[k]) if isinstance(meta.get(k),(datetime.datetime,datetime.date)) else meta.get(k)) for k in ('id','name','status','created','started','completed','last_update','last_worker')}
 safe_metadata.update(container_image=image,script_sha256=hashlib.sha256(script.encode()).hexdigest(),registered_artifacts=initial)
 # No task parameter dump, auth headers, credentials, or raw Session data.
 save(output/'task-metadata.json',safe_metadata)
 artifacts={name:fetch(session,spec,output/(name+'.artifact')) for name,spec in initial.items()}
 logs=scroll_logs(api,task.id,output/'all-log-events.jsonl')
 task.reload();after=artifact_specs(task)
 for name,spec in initial.items():assert after.get(name)==spec,'Registered source changed during snapshot'
 data=dict(kind='clearml_registered_artifacts_and_complete_logs_readback_v1',at=now(),phase=phase,
           task_id=task.id,task_status_at_start=str(safe_metadata['status']),task_status_at_end=str(task.status),
           task_metadata=ref(output/'task-metadata.json'),artifacts=artifacts,registered_specs=initial,
           registered_after=after,added_during_snapshot=sorted(set(after)-set(initial)),logs=logs,
           registered_evidence_preserved=True,all_registered_at_snapshot_start_SHA_read_back=True,
           unregistered_workdir_fully_archived=False,unregistered_workdir_policy='New bootstrap inventories/preserves old root read-only; no archive claim',
           task_mutated=False,numerical_acceptance=False)
 save(receipt,data);validate_snapshot(receipt,task.id,phase);return data

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task',required=True);ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--phase',choices=['pre_stop','post_stop','linux_qualification'],required=True);a=ap.parse_args()
 from clearml import Task
 from clearml.backend_api.session import Session
 session=Session()
 def api(service,action,payload):
  r=session.send_request(service,action,json=payload);r.raise_for_status();body=r.json();assert body['meta']['result_code']==200;return body['data']
 value=preserve(Task.get_task(task_id=a.task),api,session,a.output,a.phase)
 print(json.dumps(dict(task=a.task,receipt=str(a.output/'snapshot-complete.json'),registered_artifacts=len(value['artifacts']),log_events=value['logs']['events'],unregistered_workdir_fully_archived=False)))
if __name__=='__main__':main()
