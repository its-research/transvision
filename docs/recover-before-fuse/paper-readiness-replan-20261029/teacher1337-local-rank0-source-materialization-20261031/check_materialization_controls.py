"""Real synthetic stream/path/overwrite/integrity controls; no real source extraction."""
from pathlib import Path
import datetime,gzip,hashlib,io,json,tarfile,importlib.util,copy
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('materialization_candidate',P/'materialize_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
NAMES=sorted(['audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'])
def fixture(kind='valid'):
 data={('rank-1/0001/'+n):('original '+n).encode() for n in NAMES};raw=io.BytesIO()
 with tarfile.open(fileobj=raw,mode='w') as t:
  for name in ['rank-1','rank-1/0001']:
   h=tarfile.TarInfo(name);h.type=tarfile.DIRTYPE;t.addfile(h)
  for name,b in data.items():
   h=tarfile.TarInfo(name);h.size=len(b)
   if kind=='symlink' and name.endswith('sequence-0.sqlite'):h.type=tarfile.SYMTYPE;h.linkname='/etc/passwd';h.size=0;t.addfile(h)
   else:t.addfile(h,io.BytesIO(b))
  if kind=='duplicate':
   name=next(iter(data));h=tarfile.TarInfo(name);h.size=len(data[name]);t.addfile(h,io.BytesIO(data[name]))
  if kind=='traversal':
   h=tarfile.TarInfo('../../escaped');h.size=1;t.addfile(h,io.BytesIO(b'x'))
 encoded=gzip.compress(raw.getvalue(),mtime=0)
 inv=dict(archive_bytes=len(encoded),archive_sha256=hashlib.sha256(encoded).hexdigest(),unpacked_file_bytes=sum(map(len,data.values())),members=9,files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in data.items()])
 return encoded,inv,data
root=P/'software-controls-once';assert not root.exists();root.mkdir();checks=[]
b,inv,data=fixture();result,files=m.stream_to_local(io.BytesIO(b),inv,root/'valid')
assert len(files)==7 and all(Path(r['path']).read_bytes()==data[r['name']] for r in files);checks+=['all7 actual disk bytes and independent SHA equal source','original compressed stream SHA and member checks retained']
def reject(name,encoded,inventory,target=None):
 try:m.stream_to_local(io.BytesIO(encoded),inventory,target or root/name)
 except (AssertionError,ValueError,KeyError,FileExistsError,tarfile.TarError,OSError):checks.append(name+' rejected')
 else:raise AssertionError('unsafe candidate accepted '+name)
reject('existing_root',b,inv,root/'valid')
for kind in ['duplicate','symlink','traversal']:
 a,c,_=fixture(kind);reject(kind,a,c)
c=copy.deepcopy(inv);c['files'][0]['sha256']='0'*64;reject('wrong_member_SHA',b,c)
c=copy.deepcopy(inv);c['archive_sha256']='0'*64;reject('wrong_compressed_SHA',b,c)
# The new sink rejects pre-existing file paths and preserves their bytes.
sink=m.Sink(root/'preexisting_file', {r['name']:r for r in inv['files']});name=inv['files'][0]['name'];dest=sink.root/name;dest.parent.mkdir(parents=True);dest.write_bytes(b'preserve')
try:sink.wrap(io.BytesIO(b'bad'),tarfile.TarInfo(name))
except FileExistsError:assert dest.read_bytes()==b'preserve';checks.append('existing_member_not_overwritten')
else:raise AssertionError('member overwritten')
# Independently rereading a modified output must reject it, even if stream hash is correct.
sink=m.Sink(root/'disk_tamper', {r['name']:r for r in inv['files']});h=sink.wrap(io.BytesIO(data[name]),tarfile.TarInfo(name));h.read();h.read();h.path.write_bytes(b'modified')
try:sink.verify_file(dict(member=name,bytes=inv['files'][0]['bytes'],sha256=inv['files'][0]['sha256']))
except AssertionError:checks.append('postwrite_disk_tamper_rejected')
else:raise AssertionError('disk tamper accepted')
record=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),original_stream_verifier_SHA=m.sha(m.OLD/'discover_registered_archive_member_SHA.py'),candidate_SHA=m.sha(P/'materialize_once.py'),synthetic_files_only=True,actual_source_archive_opened=False,network_or_numeric_calls=0)
(P/'software-controls.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
