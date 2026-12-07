"""Collect same first selected source flow; no extraction retry or payload rehash."""
from pathlib import Path
import datetime,hashlib,json
P=Path(__file__).resolve().parent
ENTRY_SHA='dbf24421812dfa680633fcdbd568b08dc47793dafabed4070d04d0517cea6934'
def ref(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):assert ref(Path(pin['path']))==pin;return json.loads(Path(pin['path']).read_bytes())
def identity(p):
 assert p.is_file() and not any(q.is_symlink() for q in [p,*p.parents]);s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def collect():
 out=P/'complete-local-selected0010-source-qualified-followup.json'
 if out.exists():
  r=json.loads(out.read_bytes());read(r['complete_flow_receipt']);read(r['actual_exit']);read(r['source_inventory'])
  for path,pin in r['qualified_file_stat_identities'].items():assert identity(Path(path))==pin
  return dict(state='already_collected_original_files_unchanged',receipt=ref(out),no_retry=True)
 a=P/'attempt-once';end=a/'actual-exit.json'
 if not end.exists():return dict(state='await_same_source_attempt_terminal',new_attempt=False)
 e=json.loads(end.read_bytes());assert e['exit_code']==0 and e['complete_receipt_written'],'Failure preserved; no automatic retry'
 start=json.loads((a/'actual-start.json').read_bytes());launch=json.loads((P/'launch-once.json').read_bytes());assert start['PID']==launch['PID'] and start['entry']==ref(P/'materialize_once.py') and start['entry']['sha256']==launch['entry_SHA']==ENTRY_SHA
 f=a/'complete-original-files-readback.json';r=json.loads(f.read_bytes());inv=read(r['source_inventory']);prov=read(r['source_provenance']);assert r['source_inventory']['sha256']=='896bf3fe8856cb01a49c334a8b9c767d576b1f49ad60e5907e25489cfc2da101' and r['source_provenance']['sha256']=='295e207a80f5b96096029fb63d8d88d78b97f29635b54d7460dbc8c02b0cad8f'
 assert r['kind']=='first_local_teacher1337_rank6_selected0010_source_materialization_v1' and r['rank']==6 and r['sequences']==['0010']
 assert r['source_task']==inv['source_task']==prov['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
 assert r['all35_original_stream_member_SHAs_passed'] and r['all41_names_sizes_types_and_directories_checked'] and r['all7_selected_original_member_stream_and_independent_disk_SHA_passed'] and r['other28_files_not_written'] and r['registered_size_SHA_URL_before_after_passed'] and r['failed0010_numeric_not_retried']
 assert not r['numeric_execution'] and not r['source_transfer'] and not r['teacher_qualified'] and not r['originals_deleted']
 assert r['whole_archive_compressed_SHA']==inv['archive_sha256']==prov['source_archive_SHA'] and r['whole_archive_compressed_bytes']==inv['archive_bytes']==prov['source_archive_bytes']
 assert identity(Path(r['source_archive_path']))==r['original_archive_stat_identity_before_after']==prov['archive_identity_before_and_after']==start['source_identity']
 expected={x['name']:x for x in inv['files']};logs=[json.loads(s) for s in (a/'progress.jsonl').read_text().splitlines()];done={x['member']:x for x in logs if x['phase']=='original_member_SHA_established'};assert len(expected)==len(done)==35 and set(expected)==set(done)
 for name,item in expected.items():assert done[name]['bytes']==item['bytes'] and done[name]['sha256']==item['sha256']
 assert {x.name for x in (a/'original/rank-6').iterdir()}=={'0010'}
 selected={k for k in expected if Path(k).parts[1]=='0010'};assert len(r['files'])==len(selected)==7 and {x['name'] for x in r['files']}==selected
 files=[];ids={}
 for x in r['files']:
  old=expected[x['name']];q=Path(x['path']);assert q.is_relative_to(a/'original') and q.stat().st_size==x['bytes']==old['bytes'] and x['sha256']==old['sha256'];ids[str(q)]=identity(q);assert ids[str(q)]==x['stat_identity_at_independent_disk_SHA']
  files.append(dict(archive_member=x['name'],path=str(q),bytes=x['bytes'],sha256=x['sha256'],independent_disk_SHA_completed_at=x['independent_disk_SHA_completed_at']))
 assert sum(x['bytes'] for x in files)==r['payload_bytes']==8027768999
 value=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='first_local_selected_rank_original_source_materialization_collection_v1',rank=6,sequences=['0010'],source_task=r['source_task'],complete_flow_receipt=ref(f),actual_exit=ref(end),source_inventory=r['source_inventory'],source_provenance=r['source_provenance'],files=files,qualified_file_stat_identities=ids,whole_archive_SHA_and_all35_stream_members_passed=True,selected7_independent_disk_SHA_and_unchanged_stat_identity_passed=True,unselected28_not_written=True,actual_started=start['at'],actual_finished=e['at'],wall_seconds=r['wall_seconds'],process_CPU_seconds=r['process_CPU_seconds'],no_large_payload_SHA_repeated_by_this_collection=True,originals_preserved=True,source_transfer=False,new_numeric_execution=False,new_teacher_qualified_sequences=0,full_A_K_complete=False)
 with out.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
 return dict(state='selected0010_original_source_complete',receipt=ref(out),source_files=7,new_numeric_execution=False)
if __name__=='__main__':print(json.dumps(collect()))
