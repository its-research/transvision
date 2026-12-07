"""Stop only after the separate preservation task's full remote readback proof.

Local duplicate backups may continue. This does not claim scientific acceptance
or independent Mac readback of partial archives. The preservation task has
compared every archived member to frozen original files AND streamed each
registered archive back from the files server with exact SHA and byte count.
"""
import datetime,hashlib,json
from pathlib import Path
from clearml import Task
from collect_and_stop_old_teacher import get,sha,EXTERNAL,OLD,P

def verify_receipt(receipt,registry,source_sha):
 assert receipt['target_task']==OLD and receipt['source_files_untouched'] is True and receipt['GPU_used'] is False
 assert receipt['original_source_sha256']==source_sha
 records=receipt['archives'];assert len(records)==5
 assert {r['key'] for r in records}=={'metadata','rank-0','rank-1','rank-2','rank-3'}
 for r in records:
  assert r['full_remote_readback'] is True and r['bytes']>0
  assert registry[r['key']]=={'bytes':r['bytes'],'sha256':r['sha256']}
  assert r['files'] and len({f['name'] for f in r['files']})==len(r['files'])
  if r['key']!='metadata':
   assert all(f['name'].startswith(r['key']+'/') for f in r['files'])
   assert any(f['name'].endswith('.sqlite') for f in r['files'])
   assert any(f['name'].endswith('/audit.jsonl') for f in r['files'])
 return records

def main():
 assert not (P/'old-stop-request.json').exists(),'already requested: inspect terminal state'
 submitted=json.loads((P/'preservation-retry-submission.json').read_text())
 helper=Task.get_task(task_id=submitted['task_id']);assert str(helper.status)=='completed'
 assert hashlib.sha256(helper.data.script.diff.encode()).hexdigest()==submitted['source_sha256']
 assert submitted['source_sha256']==sha(P/'preserve_teacher.py')
 EXTERNAL.mkdir(parents=True,exist_ok=True)
 a=helper.artifacts['preservation'];get(a,EXTERNAL/'preservation.json')
 receipt=json.loads((EXTERNAL/'preservation.json').read_text())
 registry={k:{'bytes':v.size,'sha256':v.hash} for k,v in helper.artifacts.items()}
 records=verify_receipt(receipt,registry,'da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b')
 old=Task.get_task(task_id=OLD);assert str(old.status)=='in_progress'
 assert hashlib.sha256(old.data.script.diff.encode()).hexdigest()==receipt['original_source_sha256']
 completed=[]
 for key in ['replay-rank0-sequence0000','replay-rank3-sequence0004']:
  artifact=old.artifacts[key];local=EXTERNAL/(key+'.tar.gz')
  assert local.stat().st_size==artifact.size and sha(local)==artifact.hash
  completed.append({'key':key,'bytes':artifact.size,'sha256':artifact.hash,'local_full_byte_readback':True,'path':str(local)})
 proof={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'old_task':OLD,'preservation_task':helper.id,'preservation_source_sha256':submitted['source_sha256'],'receipt_sha256':a.hash,'receipt_bytes':a.size,'receipt_path':str(EXTERNAL/'preservation.json'),'archives':records,'completed_sequences':completed,'full_remote_archive_and_member_readback_by_preservation_task':True,'all_partial_archives_Mac_readback_complete':False,'scientific_acceptance':False}
 (P/'remote-preservation-stopgate.json').write_text(json.dumps(proof,indent=2)+'\n')
 intent={'task_id':OLD,'requested_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'preservation_report':str(P/'remote-preservation-stopgate.json'),'preservation_report_sha256':sha(P/'remote-preservation-stopgate.json'),'stop_request_sent':False}
 (P/'old-stop-request.json').write_text(json.dumps(intent,indent=2)+'\n')
 result=old.stop_request(ignore_errors=False,status_message='User authorized optimized four-A100 replacement; all raw output archives and journals fully read back by preservation task '+helper.id)
 assert result.ok();intent['stop_request_sent']=True;(P/'old-stop-request.json').write_text(json.dumps(intent,indent=2)+'\n')
 print(json.dumps({'stop_requested':OLD,'remote_preservation_passed':True,'preservation_task':helper.id,'local_backup_continues':True}))
if __name__=='__main__':main()
