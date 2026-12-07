"""Linux-only opaque archive forwarding and saved-file/full-member SHA readback."""
from pathlib import Path,PurePosixPath
import sys,json,hashlib,urllib.request,base64,datetime,time,tarfile,platform
TASK='6291e52825e245a08c9a113fd80d1707';SIZE=35727575040;SHA='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
DEST='/Volumes/Data/test/recover-before-fuse/mainforest2027-6291e528-full-failure-archive-readback-20261102'
ROOT=Path('/home/lbin/rbf-mainforest6291-full-failure-archive-stream-20261102')
INDEX=Path('/home/lbin/rbf-mainforest6291-small-registered-metadata-readback-20261102/attempt-preservation-readback.json')
INDEX_SHA='6e673e34ce6286aefa17fb4d77f31acd3d85663bc4017b819362b4ffa5dd40ec'
def authority(g,entry_sha):
 assert g['approved'] is True and g['scope']=='mainforest6291_failure_archive_full_stream_readback_once'
 assert g['entry_SHA256']==entry_sha and g['source_task']==TASK and g['artifact']=='attempt-preservation'
 assert g['bytes']==SIZE and g['sha256']==SHA and g['registered_index_SHA256']==INDEX_SHA
 assert g['destination']==DEST and g['via']=='lbin@10.100.35.112' and g['source_files_host']=='http://10.100.34.118:8081'
 assert type(g['maximum_attempts']) is int and g['maximum_attempts']==1 and g['automatic_retry'] is False
 assert g['Mac_SHA_or_numerical_computation_allowed'] is False and g['payload_storage_on112_allowed'] is False
 assert g['model_or_experiment_execution_allowed'] is False and g['source_deletion_allowed'] is False

def save(path,value):
 q=path.with_name(path.name+'.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');q.replace(path)
def index():
 b=INDEX.read_bytes();assert hashlib.sha256(b).hexdigest()==INDEX_SHA;v=json.loads(b)
 assert v['archive_bytes']==SIZE and v['archive_sha256']==SHA
 rows={r['name']:r for r in v['members']};assert len(rows)==len(v['members'])==234
 return rows
class HashedReader:
 def __init__(self,stream,progress=lambda n:None):self.stream=stream;self.hash=hashlib.sha256();self.bytes=0;self.progress=progress
 def read(self,size):
  assert type(size) is int and size>=0
  b=self.stream.read(size);self.hash.update(b);self.bytes+=len(b);self.progress(self.bytes);return b

def verify_saved_stream(stream,expected,expected_size,expected_sha,progress=lambda n:None):
 reader=HashedReader(stream,progress);seen={};members=[]
 with tarfile.open(fileobj=reader,mode='r|') as archive:
  for member in archive:
   rel=PurePosixPath(member.name);assert member.isfile() and not rel.is_absolute() and '..' not in rel.parts
   assert member.name in expected and member.name not in seen and member.size==expected[member.name]['bytes']
   h=hashlib.sha256();n=0;f=archive.extractfile(member)
   for block in iter(lambda:f.read(8*1024**2),b''):h.update(block);n+=len(block)
   assert n==member.size and h.hexdigest()==expected[member.name]['sha256']
   seen[member.name]=True;members.append(dict(name=member.name,bytes=n,sha256=h.hexdigest()))
 for block in iter(lambda:reader.read(8*1024**2),b''):pass
 assert set(seen)==set(expected) and reader.bytes==expected_size and reader.hash.hexdigest()==expected_sha
 return dict(saved_archive_bytes=reader.bytes,saved_archive_sha256=reader.hash.hexdigest(),all_member_SHA_verified=True,members=members)

def main():
 assert platform.system()=='Linux' and not sys.flags.optimize
 mode=sys.argv[1];assert mode in ['forward','verify_saved']
 g=json.loads(base64.b64decode(sys.argv[2],validate=True));entry_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();authority(g,entry_sha)
 expected=index();started=datetime.datetime.now().astimezone().isoformat();clock=time.monotonic();last=[-1]
 def progress(n):
  if n//(256*1024**2)!=last[0]:
   last[0]=n//(256*1024**2);save(ROOT/('progress-'+mode+'.json'),dict(started=started,at=datetime.datetime.now().astimezone().isoformat(),stage=mode,bytes=n,total=SIZE,wall_seconds=time.monotonic()-clock,scientific_computation=False))
 if mode=='forward':
  ROOT.mkdir(exist_ok=False);save(ROOT/'authorization.json',g);save(ROOT/'start-forward.json',dict(started=started,entry_SHA256=entry_sha))
  p=json.load(sys.stdin);assert p['url'].startswith('http://10.100.34.118:8081/') and p['source_task']==TASK and p['status']=='failed'
  assert hashlib.sha256(base64.b64decode(p['script'],validate=True)).hexdigest()=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'
  class NoRedirect(urllib.request.HTTPRedirectHandler):
   def redirect_request(self,*a,**k):return None
  h=hashlib.sha256();n=0
  try:
   with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(p['url'],headers=p['headers']),timeout=120) as response:
    assert response.status==200 and response.headers.get('Content-Encoding','identity')=='identity'
    length=response.headers.get('Content-Length');assert length is None or int(length)==SIZE
    while True:
     b=response.read(8*1024**2)
     if not b:break
     n+=len(b);assert n<=SIZE;h.update(b);sys.stdout.buffer.write(b);progress(n)
   sys.stdout.buffer.flush();assert n==SIZE and h.hexdigest()==SHA
   save(ROOT/'source-http-full-SHA.json',dict(started=started,finished=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.monotonic()-clock,bytes=n,sha256=h.hexdigest(),entry_SHA256=entry_sha,source_HTTP_full_SHA_verified=True,archive_payload_saved_on112=False))
  except BaseException as exc:save(ROOT/'failure-forward.json',dict(error_type=type(exc).__name__,error=str(exc),bytes=n,automatic_retry=False));raise
 else:
  assert ROOT.is_dir() and not (ROOT/'start-verify_saved.json').exists()
  forward=json.loads((ROOT/'source-http-full-SHA.json').read_bytes());assert forward['source_HTTP_full_SHA_verified'] is True and forward['sha256']==SHA and forward['bytes']==SIZE
  save(ROOT/'start-verify_saved.json',dict(started=started,entry_SHA256=entry_sha))
  try:
   result=verify_saved_stream(sys.stdin.buffer,expected,SIZE,SHA,progress)
   result.update(started=started,finished=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.monotonic()-clock,source_HTTP_full_SHA_verified=True,archive_payload_saved_on112=False,Mac_computation=False,source_task=TASK,registered_index_sha256=INDEX_SHA,entry_SHA256=entry_sha,scientific_acceptance=False)
   save(ROOT/'saved-archive-and-all-members-SHA.json',result);print(json.dumps(result))
  except BaseException as exc:save(ROOT/'failure-verify_saved.json',dict(error_type=type(exc).__name__,error=str(exc),automatic_retry=False));raise
if __name__=='__main__':main()
