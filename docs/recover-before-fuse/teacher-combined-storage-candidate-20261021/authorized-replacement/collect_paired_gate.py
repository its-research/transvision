"""Read back the new teacher's paired gate; verify provenance, never recompute on Mac.

This establishes the scope of registered Linux reports, not full teacher acceptance.
No task, queue, worker or live source is changed.
"""
import datetime,hashlib,json,tarfile
from pathlib import Path,PurePosixPath
from verify_prefix_targets import verify_report_scope,check_result
P=Path(__file__).resolve().parent
TASK='75f081a82a3a4d4eb115437c2e27e69c'
ROOT='combined-storage-admission/'
def scan_archive(path):
 members={};documents={}
 wanted={ROOT+n for n in ['gate-result.json','paired-parity.json','independent-targets.json']}
 for variant in ['original','candidate']:
  wanted.update(ROOT+variant+'/'+n for n in ['receipt.json','plan.json','comparison-side-measurement.json'])
 with tarfile.open(path,'r|gz') as archive:
  seen=set()
  for m in archive:
   name=m.name;relative=PurePosixPath(name)
   assert not relative.is_absolute() and '..' not in relative.parts and name not in seen
   seen.add(name);assert name==ROOT.rstrip('/') or name.startswith(ROOT)
   if m.isdir():continue
   assert m.isfile(), 'archive link or special file'
   h=hashlib.sha256();n=0;data=[]
   if name in wanted:assert m.size<8*1024**2
   with archive.extractfile(m) as stream:
    for block in iter(lambda:stream.read(1024**2),b''):
     n+=len(block);h.update(block)
     if name in wanted:data.append(block)
   assert n==m.size;members[name]={'bytes':n,'sha256':h.hexdigest()}
   if name in wanted:documents[name]=json.loads(b''.join(data))
 assert wanted<=set(documents),'gate incomplete or failed; retain archive without acceptance'
 return members,documents

def validate(members,documents,plan,pins):
 def doc(n):return documents[ROOT+n]
 def digest(n):return members[ROOT+n]['sha256']
 gate=doc('gate-result.json');parity=doc('paired-parity.json');independent=doc('independent-targets.json')
 assert gate['paired_prefix_passed'] is True and gate['full46_teacher_accepted'] is False
 assert gate['paired_parity_sha256']==digest('paired-parity.json')
 assert gate['independent_targets_sha256']==digest('independent-targets.json')
 assert gate['source_binding_sha256']==plan['combined_storage_gate']['source_binding_sha256']
 verify_report_scope(parity)
 assert parity['input_plan']['configuration']==plan['configuration']
 assert independent['comparison_sha256']==digest('paired-parity.json')
 assert independent['sequence']=='0000' and independent['events']==8
 assert independent['atol']==independent['rtol']==1e-8
 assert independent['independent_target_recomputation_passed'] is True and independent['independent_trajectory_passed'] is True
 assert independent['full46_teacher_accepted'] is False and independent['full_A_K_accepted'] is False and independent['priority_training_admitted'] is False
 assert independent['source_pins']==pins
 assert independent['original_plan_sha256']=='235397f9a2fb3c3cf8f8cd068bc21f65f22d9cd36255a27f96234a379b7c4644'
 for name,expected in plan['combined_storage_gate']['members'].items():
  assert members[ROOT+'inputs/'+name]==expected
 binding=json.loads((P.parent/'full-runtime-source-binding.json').read_text())
 for name,pin in pins.items():
  archived=ROOT+'inputs/teacher-combined-storage-candidate-20261021/authorized-replacement/'+name
  assert members[archived]['sha256']==pin
 for variant,index in [('original',0),('candidate',1)]:
  prefix=variant+'/'
  receipt=doc(prefix+'receipt.json');side=doc(prefix+'plan.json');measure=doc(prefix+'comparison-side-measurement.json')
  assert receipt['fixture'] is False and receipt['status']=='software_replay_completed'
  assert receipt['completed_events']==8 and receipt['completed_sequences']==['0000']
  assert set(receipt['databases'])=={'0000'}
  for name,h in receipt['files'].items():
   assert PurePosixPath(name).name==name and digest(prefix+name)==h
  db=receipt['databases']['0000'];assert PurePosixPath(db['path']).name==db['path']
  assert digest(prefix+db['path'])==db['sha256']
  check_result(independent['results'][variant]['result'],database_sha=db['sha256'])
  assert independent['results'][variant]['result']['numeric']['labels']==parity['teacher_target_rows_compared']
  assert measure==parity['measurements'][index] and measure['variant']==variant
  assert measure['receipt_sha256']==digest(prefix+'receipt.json')
  assert measure['source_binding_sha256']==gate['source_binding_sha256']
  source_pins={r['path']:r[variant+'_sha256'] for r in binding['files'] if (r['path'].startswith('transvision/models/event_track_v2x/') and r['path'].endswith('.py')) or r['path']=='tools/event_track_v2x/persistent_mht_tracking.py'}
  assert side['source_sha256']==source_pins
  semantic=dict(side);del semantic['source_sha256'];assert semantic==parity['input_plan']
 assert digest('original/predictions.jsonl')==digest('candidate/predictions.jsonl')
 return {'scope':'0000 first 8 paired real teacher events only','events':8,'teacher_target_rows':parity['teacher_target_rows_compared'],'measurements':parity['measurements'],'registered_Linux_reports_and_output_provenance_verified':True,'independent_numeric_recomputed_locally':False,'full46_teacher_accepted':False,'priority_training_admitted':False,'full_A_K_accepted':False}

def main():
 from clearml import Task
 from collect_and_stop_old_teacher import get,sha,EXTERNAL
 task=Task.get_task(task_id=TASK)
 source=P/'teacher3407_combined_storage_candidate.py'
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==sha(source)
 plan=json.loads(task.get_parameters()['General/plan']);assert plan==json.loads((P/'replacement-plan-candidate.json').read_text())
 keys=['replay-rank-admission','replay-rank-admission-byte-readback']
 if not all(k in task.artifacts for k in keys):
  print(json.dumps({'task_id':TASK,'status':str(task.status),'gate_artifacts_ready':False,'accepted':False}));return
 target=EXTERNAL/'optimized-paired-gate';target.mkdir(exist_ok=True)
 archive=task.artifacts[keys[0]];receipt=task.artifacts[keys[1]]
 get(archive,target/'gate.tar.gz');get(receipt,target/'byte-readback.json')
 registered=json.loads((target/'byte-readback.json').read_text())
 assert registered['task_id']==TASK and registered['artifact']==keys[0] and registered['full_remote_byte_readback'] is True
 assert registered['bytes']==archive.size and registered['sha256']==archive.hash
 members,documents=scan_archive(target/'gate.tar.gz')
 report=validate(members,documents,plan,json.loads((P/'prefix-oracle-source-pins.json').read_text()))
 report.update(task_id=TASK,checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),archive_sha256=archive.hash,archive_bytes=archive.size,all_archive_members_read=True,member_count=len(members),members=members)
 (P/'paired-gate-registered-readback.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='members'}))
if __name__=='__main__':main()
