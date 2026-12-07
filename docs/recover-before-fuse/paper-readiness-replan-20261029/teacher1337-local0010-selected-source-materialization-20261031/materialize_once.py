"""First local0010 extraction; verify all rank6 stream members, write only0010."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,importlib.util,json,os,shutil,sys,time
HERE=Path(__file__).resolve().parent;P=HERE.parent;DOCS=P.parent
BASE=P/'teacher1337-local-rank0-source-materialization-20261031/materialize_once.py'
BASE_SHA='90185a435e436f40c50a542414dd1d0d4c8992a65641c26835138da5dca3238c'
PRIOR_FLOW=P/'teacher1337-local-rank0-source-materialization-20261031/complete-local-source-qualified-followup.json'
PRIOR_FLOW_SHA='6d800f3c08a66bc164ce301ab9bb65a9b7b90f368d11068846c45b7f0dfebf23'
AUTH=P/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json'
AUTH_SHA='cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
PROVENANCE=DOCS/'teacher1337-bounded-sequence-stage-20261027/rank6-local-original-member-SHA-discovery-20261028/complete-member-SHA-provenance.json'
PROVENANCE_SHA='295e207a80f5b96096029fb63d8d88d78b97f29635b54d7460dbc8c02b0cad8f'
INVENTORY=PROVENANCE.parent/'rank6-original-complete-member-SHA-inventory.json'
INVENTORY_SHA='896bf3fe8856cb01a49c334a8b9c767d576b1f49ad60e5907e25489cfc2da101'
ARCHIVE=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original-rank-transport-20261027/rank6/replay-rank6.tar.gz')
TASK='da292c8e4a084b689f8b1daedbc42cbd'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
def now():return datetime.datetime.now().astimezone().isoformat()
def identity(p):
 p=Path(p);assert p.is_file() and not any(q.is_symlink() for q in [p,*p.parents]);s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
assert sha(BASE)==BASE_SHA
spec=importlib.util.spec_from_file_location('qualified_original_disk_sink',BASE);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
class SelectiveSink(base.Sink):
 def __init__(self,root,expected,selected):
  assert selected and selected<=set(expected);super().__init__(root,expected);self.selected=set(selected)
 def wrap(self,source,member):
  if member.name in self.selected:return super().wrap(source,member)
  assert member.name in self.expected
  return source
 def verify_file(self,row):
  name=row['member']
  if name in self.selected:
   before=identity(self.handles[name].path);super().verify_file(row);assert identity(self.handles[name].path)==before
   self.verified[name].update(stat_identity_at_independent_disk_SHA=before,independent_disk_SHA_completed_at=now())
def stream_to_local(stream,inventory,root,progress=lambda r:None,selected_sequence='0010'):
 m,controls=base.load_original();expected,_=m.contract(inventory)
 selected={name for name in expected if PurePosixPath(name).parts[1]==selected_sequence};assert len(selected)==7
 sink=SelectiveSink(root,expected,selected);m.tarfile=base.TarProxy(sink)
 def observed(row):
  if row['phase']=='original_member_SHA_established':sink.verify_file(row)
  progress(row)
 try:result=m.discover(stream,inventory,observed)
 finally:sink.close()
 assert set(sink.verified)==set(sink.handles)==selected
 return result,sorted(sink.verified.values(),key=lambda x:x['name'])
def preflight():
 assert sha(BASE)==BASE_SHA and sha(PRIOR_FLOW)==PRIOR_FLOW_SHA and sha(AUTH)==AUTH_SHA and sha(PROVENANCE)==PROVENANCE_SHA and sha(INVENTORY)==INVENTORY_SHA
 auth=json.loads(AUTH.read_bytes());provenance=json.loads(PROVENANCE.read_bytes());inventory=json.loads(INVENTORY.read_bytes())
 assert auth['approved'] and auth['first_source_preparation_and_extraction_with_qualified_inputs_allowed'] and '0010' in auth['remaining_sequences'] and auth['actual_human_message']=='该系列任务全部批准'
 assert provenance['rank']==inventory['rank']==6 and provenance['source_task']==inventory['source_task']==auth['source_task']==TASK
 assert provenance['new_inventory_SHA']==INVENTORY_SHA and provenance['complete_original_member_count']==len(inventory['files'])==35 and provenance['complete_original_directory_count']==6
 assert provenance['current_platform_before_after_size_SHA_and_URL_unchanged'] and inventory['all_registered_original_archive_bytes_SHA_verified'] and inventory['all_member_names_sizes_types_and_directories_verified']
 before=identity(ARCHIVE);assert before==provenance['archive_identity_before_and_after'] and before[2]==inventory['archive_bytes']==34284235654 and inventory['archive_sha256']==provenance['source_archive_SHA']
 selected=[r for r in inventory['files'] if PurePosixPath(r['name']).parts[1]=='0010'];assert len(selected)==7;payload=sum(r['bytes'] for r in selected)
 assert shutil.disk_usage(HERE).free>2*payload+8*1024**3
 return provenance,inventory,before,payload
def main():
 assert not sys.flags.optimize and not (HERE/'attempt-once').exists(),'Inspect same attempt; never retry'
 provenance,inventory,before,payload=preflight();m,controls=base.load_original()
 from clearml import Task
 task=Task.get_task(task_id=TASK);task.reload();asset=task.artifacts['replay-rank6'];assert str(task.status)=='completed' and asset.size==inventory['archive_bytes'] and asset.hash==inventory['archive_sha256'];url=asset.url
 attempt=HERE/'attempt-once';attempt.mkdir();started=time.monotonic();cpu=time.process_time();out=None;failure=None
 save(attempt/'actual-start.json',dict(at=now(),PID=os.getpid(),entry=ref(Path(__file__)),source_archive=str(ARCHIVE),source_identity=before,inventory=ref(INVENTORY),source_provenance=ref(PROVENANCE),authority=ref(AUTH),predecessor_source=ref(PRIOR_FLOW),selected_sequence='0010',expected_selected_files=7,expected_selected_payload_bytes=payload,whole_archive_stream_members=35,source_transfer=False,numeric_execution=False,automatic_retry=False))
 try:
  with (attempt/'progress.jsonl').open('x') as log:
   def progress(row):log.write(json.dumps(dict(at=now(),**row))+'\n');log.flush()
   with ARCHIVE.open('rb') as stream:result,files=stream_to_local(stream,inventory,attempt/'original',progress)
  assert identity(ARCHIVE)==before and sha(INVENTORY)==INVENTORY_SHA and sha(PROVENANCE)==PROVENANCE_SHA and sha(AUTH)==AUTH_SHA and sha(BASE)==BASE_SHA
  task.reload();asset=task.artifacts['replay-rank6'];assert str(task.status)=='completed' and asset.size==result['archive_bytes'] and asset.hash==result['archive_sha256'] and asset.url==url
  for path,pin in controls['source_code_pins'].items():assert sha(path)==pin
  assert len(result['files'])==35 and result['members']==41 and len(files)==7 and sum(r['bytes'] for r in files)==payload
  out=dict(at=now(),kind='first_local_teacher1337_rank6_selected0010_source_materialization_v1',source_task=TASK,rank=6,sequences=['0010'],source_inventory=ref(INVENTORY),source_provenance=ref(PROVENANCE),source_archive_path=str(ARCHIVE),original_archive_stat_identity_before_after=before,whole_archive_compressed_SHA=result['archive_sha256'],whole_archive_compressed_bytes=result['archive_bytes'],all35_original_stream_member_SHAs_passed=True,all41_names_sizes_types_and_directories_checked=True,all7_selected_original_member_stream_and_independent_disk_SHA_passed=True,other28_files_not_written=True,registered_size_SHA_URL_before_after_passed=True,files=files,payload_bytes=payload,wall_seconds=time.monotonic()-started,process_CPU_seconds=time.process_time()-cpu,source_transfer=False,numeric_execution=False,teacher_qualified=False,failed0010_numeric_not_retried=True,originals_deleted=False,automatic_retry=False)
  save(attempt/'complete-original-files-readback.json',out)
 except BaseException as e:
  failure=dict(at=now(),type=type(e).__name__,message=str(e),wall_seconds=time.monotonic()-started,partial_outputs_preserved=True,automatic_retry=False);save(attempt/'failure.json',failure);raise
 finally:save(attempt/'actual-exit.json',dict(at=now(),exit_code=1 if failure else 0,complete_receipt_written=out is not None))
if __name__=='__main__':main()
