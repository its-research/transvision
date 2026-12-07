"""Synthetic capacity and malformed-archive checks on112; no real data read."""
from pathlib import Path
import base64,json,subprocess,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,base64,json,hashlib,types,io,gzip,tarfile,copy,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/collection-storage-source');root.mkdir(exist_ok=True);pins={}
for name,encoded in p.items():
 b=base64.b64decode(encoded,validate=True);compile(b,name,'exec');q=root/name
 if q.exists():assert q.read_bytes()==b
 else:q.write_bytes(b)
 pins[name]=hashlib.sha256(b).hexdigest()
sys.path.insert(0,str(root));import collection_storage_admission as module
files={n:(n.encode()*9) for n in module.REPLAY_FILES};files['admission.json']=b'{}'
def fixture(entries):
 raw=io.BytesIO()
 with tarfile.open(fileobj=raw,mode='w') as tar:
  for name,payload,kind in entries:
   m=tarfile.TarInfo(name);m.size=len(payload)
   if kind=='symlink':m.type=tarfile.SYMTYPE;m.linkname='/escape';m.size=0;tar.addfile(m)
   else:tar.addfile(m,io.BytesIO(payload))
 return gzip.compress(raw.getvalue(),mtime=0)
entries=[('complete-unit-0006/'+('' if n=='admission.json' else 'replay/')+n,b,'file') for n,b in files.items()]
raw=fixture(entries);seal=dict(events=304,files={n:dict(bytes=len(files[n])) for n in module.REPLAY_FILES})
args=dict(archive_bytes=len(raw),archive_sha256=hashlib.sha256(raw).hexdigest(),seal=seal)
stream=io.BytesIO(raw+b'UNREAD_NEXT_FRAME');plan=module.archive_sizes(stream,**args)
assert stream.read()==b'UNREAD_NEXT_FRAME' and plan['all_materialized_member_bytes']==sum(map(len,files.values()))
assert plan['replay_file_count']==7 and plan['file_count']==8
rejections=[]
for name,changed in [('missing_replay',entries[:-1]),('duplicate',entries+[entries[0]]),('unsafe',entries+[('../escape',b'x','file')]),('wrong_root',entries+[('another-root/file',b'x','file')]),('symlink',entries+[('complete-unit-0006/link',b'','symlink')])]:
 # Ensure the missing replay fixture really removes a replay file, not admission.
 if name=='missing_replay':changed=[r for r in entries if r[0].endswith('receipt.json') is False]
 altered=fixture(changed);a=dict(args,archive_bytes=len(altered),archive_sha256=hashlib.sha256(altered).hexdigest())
 try:module.archive_sizes(io.BytesIO(altered),**a)
 except AssertionError:rejections.append(name)
 else:raise AssertionError('Invalid archive accepted '+name)
for label,mutate in [('wrong_SHA',lambda a:a.update(archive_sha256='0'*64)),('wrong_seal_size',lambda a:a['seal']['files']['receipt.json'].update(bytes=123456)),('wrong_events',lambda a:a['seal'].update(events=303))]:
 a=copy.deepcopy(args);mutate(a)
 try:module.archive_sizes(io.BytesIO(raw),**a)
 except AssertionError:rejections.append(label)
 else:raise AssertionError('Invalid binding accepted '+label)
artifacts={'archive':dict(bytes=len(raw)),'seal':dict(bytes=1000)};GB=1024**3
ok=module.capacity(plan,artifacts,storage_kind='shared_memory',available_bytes=8*GB,MemAvailable_bytes=20*GB);assert ok['admitted']
for label,kind,free,mem in [('low_tmpfs','shared_memory',1,20*GB),('low_RAM','shared_memory',8*GB,1),('low_disk','disk',1,20*GB),('low_RAM_disk','disk',20*GB,1)]:
 assert not module.capacity(plan,artifacts,storage_kind=kind,available_bytes=free,MemAvailable_bytes=mem)['admitted'];rejections.append(label)
boundary=ok['required_bytes']+64*1024**2
assert not module.capacity(plan,artifacts,storage_kind='shared_memory',available_bytes=boundary,MemAvailable_bytes=20*GB)['admitted'];rejections.append('exact_free_boundary')
bad=copy.deepcopy(artifacts);bad['archive']['bytes']=True
try:module.capacity(plan,bad,storage_kind='disk',available_bytes=20*GB,MemAvailable_bytes=20*GB)
except AssertionError:rejections.append('bool_size')
else:raise AssertionError('Boolean bytes accepted')
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),source_pins=pins,valid_full_archive_SHA_and_exact_sizes_passed=True,framed_following_file_not_consumed=True,rejection_count=len(rejections),rejections=rejections,positive_sufficient_tmpfs_capacity_passed=True,real_registered_artifact_downloaded=False,payload_extracted_or_deleted=False,numeric_or_model_executed=False,Mac_computation=False,actual_collection_storage_admitted=False)))
'''
payload={n:base64.b64encode((D/n).read_bytes()).decode() for n in ['historical_archive_stream.py','collection_storage_admission.py']}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
with (D/'collection-storage-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
with (D/'collection-storage-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
