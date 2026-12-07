"""Selective real tar stream controls; other sequences must not be copied."""
from pathlib import Path
import copy,datetime,gzip,hashlib,importlib.util,io,json,tarfile
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('selected_original_source',P/'materialize_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
NAMES=sorted(['audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'])
def fixture(kind='valid'):
 data={('rank-6/'+sid+'/'+n):('original '+sid+' '+n).encode() for sid in ['0010','0032'] for n in NAMES};raw=io.BytesIO()
 with tarfile.open(fileobj=raw,mode='w') as t:
  for name in ['rank-6','rank-6/0010','rank-6/0032']:
   h=tarfile.TarInfo(name);h.type=tarfile.DIRTYPE;t.addfile(h)
  for name,b in data.items():
   h=tarfile.TarInfo(name);h.size=len(b)
   if kind=='symlink' and name=='rank-6/0032/sequence-0.sqlite':h.type=tarfile.SYMTYPE;h.linkname='/etc/passwd';h.size=0;t.addfile(h)
   else:t.addfile(h,io.BytesIO(b))
  if kind=='duplicate':
   name=next(iter(data));h=tarfile.TarInfo(name);h.size=len(data[name]);t.addfile(h,io.BytesIO(data[name]))
  if kind=='traversal':
   h=tarfile.TarInfo('../../escaped');h.size=1;t.addfile(h,io.BytesIO(b'x'))
 encoded=gzip.compress(raw.getvalue(),mtime=0);inv=dict(archive_bytes=len(encoded),archive_sha256=hashlib.sha256(encoded).hexdigest(),unpacked_file_bytes=sum(map(len,data.values())),members=17,files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in data.items()]);return encoded,inv,data
root=P/'software-controls-v2-once';assert not root.exists();root.mkdir();checks=[]
b,inv,data=fixture();result,files=m.stream_to_local(io.BytesIO(b),inv,root/'valid')
assert len(files)==7 and all(Path(r['path']).read_bytes()==data[r['name']] for r in files) and not (root/'valid/rank-6/0032').exists();checks.append('only7 selected exact byte files written;other7 not copied')
assert len(result['files'])==14 and result['archive_sha256']==inv['archive_sha256'];checks.append('all14 stream SHA and whole compressed SHA verified')
def reject(name,encoded,inventory,target=None,sequence='0010'):
 try:m.stream_to_local(io.BytesIO(encoded),inventory,target or root/name,selected_sequence=sequence)
 except (AssertionError,ValueError,KeyError,FileExistsError,tarfile.TarError,OSError):checks.append(name+' rejected')
 else:raise AssertionError('unsafe candidate accepted '+name)
reject('existing_root',b,inv,root/'valid')
for kind in ['duplicate','symlink','traversal']:
 a,c,_=fixture(kind);reject(kind,a,c)
for label,index in [('selected_SHA',0),('unselected_SHA',7)]:
 c=copy.deepcopy(inv);c['files'][index]['sha256']='0'*64;reject(label,b,c)
c=copy.deepcopy(inv);c['archive_sha256']='0'*64;reject('wrong_compressed_SHA',b,c)
reject('absent_selected_sequence',b,inv,sequence='0037')
expected={r['name']:r for r in inv['files']};name=inv['files'][0]['name'];sink=m.SelectiveSink(root/'preexisting_member',expected,{name});dest=sink.root/name;dest.parent.mkdir(parents=True);dest.write_bytes(b'preserve')
try:sink.wrap(io.BytesIO(b'bad'),tarfile.TarInfo(name))
except FileExistsError:assert dest.read_bytes()==b'preserve';checks.append('existing selected file not overwritten')
else:raise AssertionError('selected file overwritten')
sink=m.SelectiveSink(root/'disk_tamper',expected,{name});h=sink.wrap(io.BytesIO(data[name]),tarfile.TarInfo(name));h.read();h.read();h.path.write_bytes(b'changed')
try:sink.verify_file(dict(member=name,bytes=expected[name]['bytes'],sha256=expected[name]['sha256']))
except AssertionError:checks.append('postwrite disk tamper rejected')
else:raise AssertionError('disk tamper accepted')
x=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),candidate_SHA=m.sha(P/'materialize_once.py'),qualified_disk_sink_source_SHA=m.BASE_SHA,original_stream_verifier_SHA=m.sha(m.base.OLD/'discover_registered_archive_member_SHA.py'),synthetic_files_only=True,actual_source_archive_opened=False,network_or_numeric_calls=0)
with (P/'software-controls-v2.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
