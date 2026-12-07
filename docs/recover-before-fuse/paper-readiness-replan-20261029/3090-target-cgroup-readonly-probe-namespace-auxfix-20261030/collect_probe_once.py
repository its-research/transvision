"""Read registered diagnostic artifact only; never rerun diagnostic or teacher."""
from pathlib import Path
import argparse,hashlib,json,datetime
HERE=Path(__file__).resolve().parent
KEY='current-teacher-CPU-readonly-observation'
FILES='http://10.100.34.118:8081/'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.absolute()
 assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not out.exists()
 assert not any(p.is_symlink() for p in [out,*out.parents]);out.mkdir()
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 submission=json.loads((HERE/'submission.json').read_bytes());task=Task.get_task(task_id=submission['task_id']);task.reload()
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==submission['probe_SHA']==sha(HERE/'probe.py')
 metadata=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,status=str(task.status),last_worker=task.data.to_dict().get('last_worker'),registered_artifacts=list(task.artifacts),teacher_task_changes=0,automatic_retry=False)
 (out/'platform-observation.json').write_text(json.dumps(metadata,indent=2)+'\n')
 if str(task.status) not in ('completed','failed','stopped') or KEY not in task.artifacts:print(json.dumps(metadata));return
 item=task.artifacts[KEY];assert item.url.startswith(FILES) and 0<item.size<=4*1024**2 and len(item.hash)==64
 dest=out/'original-metadata-artifact.json';session=Session()
 with requests.get(item.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,90)) as response:
  assert response.status_code==200;response.raw.decode_content=False
  with dest.open('xb') as f:
   for b in iter(lambda:response.raw.read(65536),b''):f.write(b)
 assert dest.stat().st_size==item.size and sha(dest)==item.hash
 r=json.loads(dest.read_bytes());assert r['target_task']=='18abed2123c14d63ac411ec7ea6ba611' and r['probe_SHA']==submission['probe_SHA']
 assert r['numeric_work'] is r['GPU_calls'] is r['signals_sent'] is r['resource_limits_set'] is False
 task.reload();assert task.artifacts[KEY].hash==item.hash and task.artifacts[KEY].size==item.size
 proof=dict(metadata,artifact_bytes=item.size,artifact_SHA=item.hash,full_SHA_readback=True,target_processes=r['matched_processes'],quota_visibility_complete_processes=[p['PID'] for p in r['processes'] if p['cgroup']['ancestor_visibility_complete']],resource_admission_or_new_parallelism_not_automatically_authorized=True,numerical_acceptance=False,teacher_task_changes=0)
 (out/'complete-metadata-SHA-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
if __name__=='__main__':main()
