"""Full byte preservation readback before the user-authorized teacher stop.

Never mark status manually, delete/reset a task, or signal unrelated processes.
This script requests normal ClearML stop only after all required archives pass.
"""
import argparse,datetime,hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath
from urllib.parse import urlsplit
import requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
OLD='2642a57055da45d19d817b131d84fac1'
EXTERNAL=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-authorized-replacement-20261021')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def get(a,target):
 assert urlsplit(a.url).netloc=='10.100.34.118:8081'
 if target.exists():
  assert target.stat().st_size==a.size and sha(target)==a.hash
  return
 assert shutil.disk_usage(target.parent).free>a.size+1024**3
 partial=target.with_suffix(target.suffix+'.part');assert not partial.exists(),'prior partial preserved; inspect rather than overwrite'
 h=hashlib.sha256();size=0
 with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),timeout=(15,120),stream=True,allow_redirects=False) as r:
  r.raise_for_status();r.raw.decode_content=False
  with partial.open('xb') as out:
   for b in iter(lambda:r.raw.read(1024**2),b''):
    size+=len(b);assert size<=a.size;h.update(b);out.write(b)
 assert size==a.size and h.hexdigest()==a.hash
 partial.rename(target)
 assert sha(target)==a.hash

def verify_partial_archive(path,records):
 expected={r['name']:r for r in records};assert len(expected)==len(records)
 seen=set()
 with tarfile.open(path,'r|gz') as tar:
  for m in tar:
   name=m.name;assert m.isfile() and name in expected and name not in seen
   assert not PurePosixPath(name).is_absolute() and '..' not in PurePosixPath(name).parts
   seen.add(name);e=expected[name];assert m.size==e['bytes']
   h=hashlib.sha256();n=0
   with tar.extractfile(m) as src:
    for b in iter(lambda:src.read(1024**2),b''):n+=len(b);h.update(b)
   assert n==e['bytes'] and h.hexdigest()==e['sha256']
 assert seen==set(expected)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--request-stop',action='store_true');args=parser.parse_args()
 submitted=json.loads((P/'preservation-retry-submission.json').read_text())
 helper=Task.get_task(task_id=submitted['task_id']);assert str(helper.status)=='completed'
 assert hashlib.sha256(helper.data.script.diff.encode()).hexdigest()==submitted['source_sha256']
 old=Task.get_task(task_id=OLD);assert str(old.status) in ('in_progress','stopped')
 EXTERNAL.mkdir(parents=True,exist_ok=True)
 get(helper.artifacts['preservation'],EXTERNAL/'preservation.json')
 receipt=json.loads((EXTERNAL/'preservation.json').read_text())
 assert receipt['target_task']==OLD and receipt['GPU_used'] is False and receipt['source_files_untouched'] is True
 assert receipt['original_source_sha256']=='da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b'
 assert {r['key'] for r in receipt['archives']}=={'metadata','rank-0','rank-1','rank-2','rank-3'}
 done=[]
 for rec in receipt['archives']:
  a=helper.artifacts[rec['key']];assert a.hash==rec['sha256'] and a.size==rec['bytes'] and rec['full_remote_readback']
  target=EXTERNAL/(rec['key']+'.tar.gz');get(a,target);verify_partial_archive(target,rec['files'])
  done.append({'key':rec['key'],'path':str(target),'bytes':a.size,'sha256':a.hash,'all_member_bytes_verified':True})
  print(json.dumps({'stage':'preserved_archive_independent_readback','key':rec['key'],'bytes':a.size}),flush=True)
 # Completed sequences already uploaded by the original producer remain exact originals.
 old.reload();completed=[]
 for key,a in old.artifacts.items():
  if key.startswith('replay-rank') and '-sequence' in key and not key.endswith(('-storage','-byte-readback')):
   target=EXTERNAL/(key+'.tar.gz');get(a,target)
   index=EXTERNAL/(key+'-storage.json');get(old.artifacts[key+'-storage'],index)
   rec=json.loads(index.read_text());assert rec['task_id']==OLD and rec['remote_full_byte_readback']
   assert rec['archive_sha256']==a.hash and rec['archive_bytes']==a.size
   records=[dict(name=rec['archive_member_root']+'/'+r['path'],bytes=r['bytes'],sha256=r['sha256']) for r in rec['members']]
   # Producer archives include directory entries; check files through indexed names.
   expected={r['name']:r for r in records};seen=set()
   with tarfile.open(target,'r|gz') as tar:
    for m in tar:
     if m.isdir():continue
     assert m.isfile() and m.name in expected and m.name not in seen
     seen.add(m.name);e=expected[m.name];assert m.size==e['bytes'];h=hashlib.sha256();n=0
     with tar.extractfile(m) as src:
      for b in iter(lambda:src.read(1024**2),b''):n+=len(b);h.update(b)
     assert n==e['bytes'] and h.hexdigest()==e['sha256']
   assert seen==set(expected)
   completed.append({'artifact':key,'path':str(target),'sha256':a.hash,'bytes':a.size,'all_member_bytes_verified':True})
 assert {'replay-rank0-sequence0000','replay-rank3-sequence0004'}<={r['artifact'] for r in completed}
 report={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'old_task':OLD,'preservation_task':helper.id,'raw_snapshot_kind':receipt['snapshot_kind'],'archives':done,'completed_sequences':completed,'full_registered_archive_and_member_readback':True,'no_journal_recovery_performed':True,'scientific_acceptance':False}
 (P/'preservation-full-readback.json').write_text(json.dumps(report,indent=2)+'\n')
 if args.request_stop:
  assert not (P/'old-stop-request.json').exists(),'stop already requested; inspect status'
  old.reload();assert str(old.status)=='in_progress'
  intent={'task_id':OLD,'requested_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preservation_report_sha256':sha(P/'preservation-full-readback.json'),'stop_request_sent':False}
  (P/'old-stop-request.json').write_text(json.dumps(intent,indent=2)+'\n')
  result=old.stop_request(ignore_errors=False,status_message='User authorized optimized four-A100 replacement; existing outputs and journals fully preserved and read back')
  assert result.ok()
  intent['stop_request_sent']=True;(P/'old-stop-request.json').write_text(json.dumps(intent,indent=2)+'\n')
  print(json.dumps({'stop_requested':OLD,'preservation_passed':True}))
if __name__=='__main__':main()
