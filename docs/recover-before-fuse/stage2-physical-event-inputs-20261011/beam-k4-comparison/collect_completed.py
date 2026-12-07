"""Collect only complete closed experiment bytes; never restart a producer."""
from pathlib import Path,PurePosixPath
import json,hashlib,subprocess,tarfile,datetime
R=Path(__file__).resolve().parent
sub=json.loads((R/'submission.json').read_text());rid=sub['run_id']; remote='/home/lbin/rbf-independent-native-20261011/physical-event-beam-k4-'+rid
script='ROOT='+repr(remote)+'\n'+r'''
from pathlib import Path
import os,resource,json,hashlib,tarfile
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648))
r=Path(ROOT);p=r/'receipt.json'
assert p.is_file(),'NO_COMPLETED_RECEIPT: leave live producer unchanged'
d=json.loads(p.read_bytes());assert d['completed'] is True and len(d['reports'])==2
assert {x['case']:x['observations'] for x in d['reports']}=={'physical_path_crossing':84,'geometric_occlusion_reappearance':69}
assert all(x['events']==21 for x in d['reports'])
contract=json.loads((r/'execution-contract.json').read_bytes());src=Path('/home/lbin/rbf-independent-native-20261011/beam-cpu-source-8a6f708d165d44e78c4b99d1664486ac')
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for name,h in contract['source_pins'].items():assert sha(src/name)==h
for case in d['reports']:
 folder=r/case['case'];assert sha(folder/'tracker.sqlite')==case['database_sha256']
 assert not (folder/'tracker.sqlite-journal').exists()
 for t in range(0,2000001,100000):
  assert (folder/(str(t)+'-prediction.json')).is_file() and (folder/(str(t)+'-audit.json')).is_file()
files={str(p.relative_to(r)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in r.rglob('*') if p.is_file()}
assert len(files)==94 and not any(p.is_symlink() for p in r.rglob('*'))
manifest=r.parent/(r.name+'-full-readback-manifest.json');manifest.write_text(json.dumps({'files':files,'source_pins_rechecked':True,'closed_database_receipt_verified':True},indent=2))
a=r.parent/(r.name+'-full-readback.tar')
with tarfile.open(a,'x') as tar:
 for name in sorted(files):tar.add(r/name,arcname=name,recursive=False)
print(json.dumps({'archive':str(a),'archive_bytes':a.stat().st_size,'archive_sha256':sha(a),'manifest':json.loads(manifest.read_bytes())}))
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=script,text=True,capture_output=True)
if p.returncode:
 print(p.stderr);raise SystemExit(p.returncode)
meta=json.loads(p.stdout);root=R/('full-readback-'+rid);root.mkdir(exist_ok=False);a=root/'registered-candidate.tar'
subprocess.run(['scp','-q','lbin@10.100.35.112:'+meta['archive'],str(a)],check=True)
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
assert a.stat().st_size==meta['archive_bytes'] and sha(a)==meta['archive_sha256']
with tarfile.open(a) as tar:
 members=tar.getmembers();assert {x.name for x in members}==set(meta['manifest']['files'])
 for m in members:
  name=PurePosixPath(m.name);assert m.isfile() and not name.is_absolute() and '..' not in name.parts
  spec=meta['manifest']['files'][m.name];assert m.size==spec['bytes'];p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
  h=hashlib.sha256()
  with tar.extractfile(m) as source,p.open('xb') as dest:
   while chunk:=source.read(1024*1024):h.update(chunk);dest.write(chunk)
  assert h.hexdigest()==spec['sha256']
for pin in sub['input_pins']:
 assert sha(root/pin['case']/'input.json')==pin['input_sha256'];assert sha(root/pin['case']/'factors.json')==pin['factors_sha256']
receipt={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_id':rid,'full_archive_and_all94_members_verified':True,'metadata':meta,'independent_tracking_acceptance':False,'full_F_acceptance':False}
(root/'independent-byte-readback.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({'readback':str(root),'all94_members_verified':True}))
