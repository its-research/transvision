"""Read all registered failed archive members; copy only SQLite/journal and small metadata for read-only forensics."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,json,sqlite3,tarfile
B=Path('/Volumes/Data/test/recover-before-fuse');F=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026';D=F/'unit4-failed-collected-20261027'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
r=json.loads((D/'collection-receipt.json').read_bytes());assert r['status']=='failed' and r['all_registered_artifacts_full_SHA'] and r['task']=='8e05134bd9fa4b3a88b6e0217b803be2'
for row in r['artifacts'].values():assert Path(row['path']).stat().st_size==row['bytes'] and sha(row['path'])==row['sha256']
a=r['artifacts']['failed-partial-unit'];archive=Path(a['path']);assert a['bytes']==155389008 and a['sha256']=='729126848dd0caf2c5612351432e272cb011fdd9bb699eb29f6396a2520b145a'
out=F/'unit4-failed-forensics-20261027';assert not out.exists();out.mkdir();members=[];seen=set();database=None;journals=[];line_counts={};last_audit=None
with tarfile.open(archive,'r|gz') as tar:
 for member in tar:
  name=PurePosixPath(member.name);assert not name.is_absolute() and '..' not in name.parts and member.name not in seen;seen.add(member.name);assert member.isdir() or member.isfile()
  if member.isdir():continue
  stream=tar.extractfile(member);h=hashlib.sha256();size=0;copy_path=None
  if name.name.endswith(('.sqlite','.sqlite-journal','.sqlite-wal','.sqlite-shm')) or (member.size<=1024**2 and name.name.endswith('.json')):
   copy_path=out/str(name);copy_path.parent.mkdir(parents=True,exist_ok=True);target=copy_path.open('xb')
  else:target=None
  try:
   if name.name in ['audit.jsonl','predictions.jsonl']:
    count=0
    for line in stream:
     h.update(line);size+=len(line);value=json.loads(line);count+=1
     if target:target.write(line)
     if name.name=='audit.jsonl':last_audit=value
    line_counts[name.name]=count
   else:
    for block in iter(lambda:stream.read(8*1024**2),b''):
     h.update(block);size+=len(block)
     if target:target.write(block)
  finally:
   if target:target.close()
  assert size==member.size
  record={'member':member.name,'bytes':size,'sha256':h.hexdigest(),'copied_path':str(copy_path) if copy_path else None};members.append(record)
  if copy_path:assert sha(copy_path)==record['sha256']
  if name.name.endswith('.sqlite'):assert database is None;database=copy_path
  if name.name.endswith(('.sqlite-journal','.sqlite-wal','.sqlite-shm')):journals.append(str(copy_path))
assert database is not None and sha(archive)==a['sha256']
logical=None
if not journals:
 c=sqlite3.connect(database.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 try:
  integrity=c.execute('PRAGMA integrity_check').fetchall();assert integrity==[('ok',)]
  meta={k:json.loads(v) for k,v in c.execute('SELECT k,v FROM meta')};event_count=c.execute('SELECT count(*) FROM events').fetchone()[0];last=c.execute('SELECT ordinal,prediction,audit FROM events ORDER BY ordinal DESC LIMIT 1').fetchone();audit=json.loads(last[2]);pred=json.loads(last[1]);state=meta['config']['state']
  logical={'read_only_immutable':True,'integrity_check':'ok','committed_event_rows':event_count,'last_committed_ordinal':last[0],'last_frame_id':pred.get('frame_id'),'last_decision_us':pred['decision_timestamp_us'],'max_replay_operations':state['max_replay_operations'],'last_committed_state_updates':audit['state_updates'],'last_event_component_count':len(audit['components']),'top_last_committed_component_state_updates':sorted([{'component':v['component'],'nodes':v['nodes'],'state_updates':v['state_updates']} for v in audit['components']],key=lambda v:v['state_updates'],reverse=True)[:5],'meta_state':meta.get('state'),'complete180_event_acceptance':False}
 finally:c.close()
assert sha(database)==next(m['sha256'] for m in members if m['copied_path']==str(database))
result={'at':datetime.datetime.now().astimezone().isoformat(),'task':r['task'],'status':'failed','all10_registered_artifacts_full_SHA_readback':len(r['artifacts'])==10,'registered_failed_archive':a,'all_archive_members_streamed_and_SHA_recorded':True,'members':members,'JSONL_counts':line_counts,'SQLite_and_journal_original_bytes_preserved':True,'journals_retained':journals,'logical_SQLite_observation':logical,'original_archive_modified':False,'failure':'branch-state work cap exceeded; transaction not committed','root_cause_scope':'original operation cap refusal seen in child traceback; no OOM claim','failed_event_not_accepted':True,'full_sequence_accepted':False,'automatic_retry':False,'next_unit_started':False}
p=out/'failure-preservation-and-forensics.json';p.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'report':str(p),'member_count':len(members),'JSONL_counts':line_counts,'journals':journals,'logical':logical,'all_registered_SHA':True}))
