"""Run on SSH112 only after the transport process exits successfully."""
import hashlib,json,tarfile,resource,os,datetime
from pathlib import Path,PurePosixPath
os.sched_setaffinity(0,{0});resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
BASE=Path('/home/lbin/rbf-independent-native-20261011')
ARCHIVE=BASE/'rbf-v2v2027-full-cache-1857db08.tar'
DEST=BASE/'full-cache-seed2027-1857db08'
PINS={'train':'0f2766512168afeade5371684c30b478022f7212d317f926490b016ffa19c7db','official_test':'88c4d428083adf316e62634412a5e7b608b045f3f546f7584a92249e243eefd4'}
def digest_file(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
assert ARCHIVE.stat().st_size==471664640,'transport incomplete'
assert digest_file(ARCHIVE)=='1857db08eb519a0ddc37eaa738522f2b7d3e3f2ea77a450c36772f02f93d5b65'
assert not DEST.exists(),'preserve prior extraction'
with tarfile.open(ARCHIVE,'r:') as t:
 members=t.getmembers();names=[m.name for m in members]
 assert len(names)==36394 and len(set(names))==len(names)
 for m in members:
  p=PurePosixPath(m.name)
  assert m.isfile() and not p.is_absolute() and len(p.parts)==2 and '..' not in p.parts and p.parts[0] in PINS
 expected={}
 for split,pin in PINS.items():
  name=split+'/manifest.json';b=t.extractfile(name).read();assert hashlib.sha256(b).hexdigest()==pin
  manifest=json.loads(b);assert manifest['split']==split and manifest['gt_in_cache'] is False
  expected[name]=(len(b),pin)
  for e in manifest['frames']:
   for k in ['metadata','arrays']:
    r=e[k];name=split+'/'+r['path'];assert name not in expected
    expected[name]=(r['bytes'],r['sha256'])
 assert set(expected)==set(names)
 # Verify all bytes before creating the new destination.
 for m in members:
  size,pin=expected[m.name];assert m.size==size
  h=hashlib.sha256()
  with t.extractfile(m) as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  assert h.hexdigest()==pin,m.name
 DEST.mkdir()
 for split in PINS:(DEST/split).mkdir()
 for m in members:
  p=DEST/m.name
  with p.open('xb') as out,t.extractfile(m) as f:
   for b in iter(lambda:f.read(1048576),b''):out.write(b)
  assert p.stat().st_size==expected[m.name][0] and digest_file(p)==expected[m.name][1]
assert digest_file(ARCHIVE)=='1857db08eb519a0ddc37eaa738522f2b7d3e3f2ea77a450c36772f02f93d5b65'
o=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),members=len(expected),manifest_sha256=PINS,archive_sha256=digest_file(ARCHIVE),destination=str(DEST),all_remote_member_bytes_verified=True,all_extracted_bytes_reverified=True,cpu_affinity=sorted(os.sched_getaffinity(0)),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0],scientific_acceptance=False)
with (BASE/'full-cache-seed2027-1857db08-receipt.json').open('x') as f:json.dump(o,f,indent=2)
print(json.dumps(o),flush=True)
