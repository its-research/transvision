"""First local source materialization only, using unchanged original stream verifier."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys,time,tarfile
HERE=Path(__file__).resolve().parent;P=HERE.parent;DOCS=P.parent
OLD=DOCS/'teacher1337-bounded-sequence-stage-20261027'
AUTH=P/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json'
AUTH_SHA='cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
RECEIPT=DOCS/'authorized-followthrough-20261029T0733/local-rank01-member-readback/rank0/complete-member-readback.json'
RECEIPT_SHA='65cbd0a72d149d076d62f973d0178e3ac69a1b066dbb5ce130aff7be89411aca'
ARCHIVE=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original-rank-transport-20261027/rank0/replay-rank0.tar.gz')
TASK='da292c8e4a084b689f8b1daedbc42cbd';SEQUENCES=['0000', '0018', '0034', '0049', '0066', '0081']

def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(p):
 p=Path(p);assert p.is_file() and not any(q.is_symlink() for q in [p,*p.parents]);s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def ref(p):p=Path(p);return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def save(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def load_original():
 controls=json.loads((OLD/'registered-archive-member-SHA-discovery-local-controls-20261028.json').read_bytes());assert controls['checks_passed']==17
 for path,pin in controls['source_code_pins'].items():assert sha(path)==pin
 sys.path.insert(0,str(OLD));spec=importlib.util.spec_from_file_location('unchanged_original_registered_stream_verifier',OLD/'discover_registered_archive_member_SHA.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m,controls

class DiskTee:
 def __init__(self,source,path):self.source=source;self.file=path.open('xb');self.path=path;self.closed=False
 def close(self):
  if not self.closed:self.file.flush();os.fsync(self.file.fileno());self.file.close();self.closed=True
 def read(self,n=-1):
  b=self.source.read(n)
  if b:self.file.write(b)
  else:self.close()
  return b

class Sink:
 def __init__(self,root,expected):
  self.root=Path(root);assert not self.root.exists() and not any(q.is_symlink() for q in [self.root,*self.root.parents]);self.root.mkdir();self.expected=expected;self.handles={};self.verified={}
 def wrap(self,source,member):
  name=member.name;p=PurePosixPath(name);assert name in self.expected and not p.is_absolute() and '..' not in p.parts and len(p.parts)==3 and str(p)==name and '\\' not in name
  assert name not in self.handles
  dest=self.root.joinpath(*p.parts);dest.parent.mkdir(parents=True,exist_ok=True);assert not any(q.is_symlink() for q in [dest,*dest.parents]);tee=DiskTee(source,dest);self.handles[name]=tee;return tee
 def verify_file(self,row):
  name=row['member'];h=self.handles[name];assert h.closed and self.expected[name]['bytes']==row['bytes'] and self.expected[name]['sha256']==row['sha256'];assert h.path.stat().st_size==row['bytes'] and sha(h.path)==row['sha256'];self.verified[name]=dict(name=name,path=str(h.path.resolve()),bytes=row['bytes'],sha256=row['sha256'])
 def close(self):
  for h in self.handles.values():h.close()

class TarProxy:
 def __init__(self,sink):self.sink=sink
 def open(self,*a,**k):
  original=tarfile.open(*a,**k);sink=self.sink
  class Wrapped:
   def __enter__(self):original.__enter__();return self
   def __exit__(self,*args):return original.__exit__(*args)
   def __iter__(self):return iter(original)
   def extractfile(self,member):return sink.wrap(original.extractfile(member),member)
  return Wrapped()

def stream_to_local(stream,inventory,root,progress=lambda r:None):
 m,controls=load_original();expected,_=m.contract(inventory);sink=Sink(root,expected);m.tarfile=TarProxy(sink)
 def observed(row):
  if row['phase']=='original_member_SHA_established':sink.verify_file(row)
  progress(row)
 try:result=m.discover(stream,inventory,observed)
 finally:sink.close()
 assert set(sink.verified)==set(expected)
 return result,sorted(sink.verified.values(),key=lambda x:x['name'])

def main():
 assert not sys.flags.optimize and not (HERE/'attempt-once').exists(),'Inspect same attempt, never retry'
 assert sha(Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-local-rank1-source-materialization-20261031/complete-local-source-qualified-followup.json'))=='80b6311b5e76a0f307917463e1a180d1ce2764fe332cfd15ad780ed127b3cf67','Prior local source flow must fully qualify first'
 assert sha(AUTH)==AUTH_SHA and sha(RECEIPT)==RECEIPT_SHA
 auth=json.loads(AUTH.read_bytes());old=json.loads(RECEIPT.read_bytes());assert auth['approved'] and auth['first_source_preparation_and_extraction_with_qualified_inputs_allowed'] and auth['actual_human_message']=='该系列任务全部批准'
 assert auth['source_task']==old['source_task']==TASK and old['rank']==0
 assert set(SEQUENCES)==set(old['sequences']) and set(SEQUENCES)<=set(auth['remaining_sequences'])
 assert old['complete_stream_and_member_readback_passed'] and old['member_hashes_all_equal_original_inventory'] and old['current_registered_artifact_size_SHA_before_after_passed']
 before=identity(ARCHIVE);assert before==old['original_archive_stat_identity_before_after'] and before[2]==old['archive_bytes']
 expected={r['name']:r for r in old['files']};assert len(expected)==42 and sum(r['bytes'] for r in expected.values())==72499703277
 assert shutil.disk_usage(HERE).free>2*72499703277+8*1024**3
 from clearml import Task
 task=Task.get_task(task_id=TASK);task.reload();asset=task.artifacts['replay-rank0'];assert str(task.status)=='completed' and asset.size==old['archive_bytes'] and asset.hash==old['archive_sha256'];url=asset.url
 m,controls=load_original();attempt=HERE/'attempt-once';attempt.mkdir();started=time.monotonic();cpu=time.process_time();out=None;failure=None
 save(attempt/'actual-start.json',dict(at=now(),PID=os.getpid(),source_archive=str(ARCHIVE),source_identity=before,source_receipt=ref(RECEIPT),authority=ref(AUTH),entry=ref(__file__),expected_files=42,expected_bytes=72499703277,sequences=SEQUENCES,source_transfer=False,numeric_execution=False,automatic_retry=False))
 try:
  with (attempt/'progress.jsonl').open('x') as log:
   def progress(row):log.write(json.dumps(dict(at=now(),**row))+'\n');log.flush()
   with ARCHIVE.open('rb') as stream:result,files=stream_to_local(stream,old,attempt/'original',progress)
  assert identity(ARCHIVE)==before and sha(RECEIPT)==RECEIPT_SHA and sha(AUTH)==AUTH_SHA
  task.reload();asset=task.artifacts['replay-rank0'];assert str(task.status)=='completed' and asset.size==result['archive_bytes'] and asset.hash==result['archive_sha256'] and asset.url==url
  for path,pin in controls['source_code_pins'].items():assert sha(path)==pin
  out=dict(at=now(),kind='first_local_teacher1337_rank0_original_source_materialization_v1',source_task=TASK,sequences=SEQUENCES,source_receipt=ref(RECEIPT),source_archive_path=str(ARCHIVE),original_archive_stat_identity_before_after=before,whole_archive_compressed_SHA=result['archive_sha256'],whole_archive_compressed_bytes=result['archive_bytes'],all42_original_member_stream_and_independent_disk_SHA_passed=True,all49_member_names_sizes_types_and_directories_checked=True,registered_size_SHA_URL_before_after_passed=True,files=files,payload_bytes=sum(r['bytes'] for r in files),wall_seconds=time.monotonic()-started,process_CPU_seconds=time.process_time()-cpu,source_transfer=False,numeric_execution=False,teacher_qualified=False,originals_deleted=False,automatic_retry=False)
  save(attempt/'complete-original-files-readback.json',out)
 except BaseException as e:
  failure=dict(at=now(),type=type(e).__name__,message=str(e),wall_seconds=time.monotonic()-started,partial_outputs_preserved=True,automatic_retry=False);save(attempt/'failure.json',failure);raise
 finally:save(attempt/'actual-exit.json',dict(at=now(),exit_code=1 if failure else 0,complete_receipt_written=out is not None))
if __name__=='__main__':main()
