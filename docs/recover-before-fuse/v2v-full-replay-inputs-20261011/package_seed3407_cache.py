"""Package every manifest-bound seed3407 payload; verify archive bytes independently."""
import datetime, hashlib, io, json, tarfile
from pathlib import Path
R=Path(__file__).resolve().parent
D=R.parent/'v2v-native-training-3090-dependency-candidate-20261011'
receipt=D/'native3407-full-cache-byte-readback.json'
raw=receipt.read_bytes(); accepted=json.loads(raw)
base=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
out=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v-full-replay-seed3407-20261011')
out.mkdir(exist_ok=True)
archive=out/'full-cache.tar'; expected={}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
with archive.open('xb') as target, tarfile.open(fileobj=target,mode='w',format=tarfile.USTAR_FORMAT) as t:
 for row in accepted['splits']:
  split=row['split'];root=base/(split+'-seed3407')/'cache'
  mb=(root/'manifest.json').read_bytes();assert hashlib.sha256(mb).hexdigest()==row['manifest_sha256']
  m=json.loads(mb);assert m['gt_in_cache'] is False and m['split']==split
  files=[('manifest.json',len(mb),row['manifest_sha256'])]
  for frame in m['frames']:
   for kind in ('metadata','arrays'):
    a=frame[kind];files.append((a['path'],a['bytes'],a['sha256']))
  assert len(files)==row['files']+1
  for name,size,pin in files:
   p=root/name;assert p.resolve().is_relative_to(root.resolve()) and len(Path(name).parts)==1
   key=split+'/'+name;assert key not in expected
   assert p.stat().st_size==size and digest(p)==pin
   expected[key]={'bytes':size,'sha256':pin}
   info=tarfile.TarInfo(key);info.size=size;info.mode=0o644;info.mtime=0
   with p.open('rb') as f:t.addfile(info,f)
with tarfile.open(archive,'r:') as t:
 members=t.getmembers();assert len(members)==len(expected) and {m.name for m in members}==set(expected)
 for m in members:
  assert m.isfile() and m.size==expected[m.name]['bytes'];h=hashlib.sha256()
  with t.extractfile(m) as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  assert h.hexdigest()==expected[m.name]['sha256']
record={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':3407,'source_readback_sha256':hashlib.sha256(raw).hexdigest(),'archive':str(archive),'bytes':archive.stat().st_size,'sha256':digest(archive),'members':len(expected),'all_archive_members_independently_read':True,'manifest_sha256':{r['split']:r['manifest_sha256'] for r in accepted['splits']},'remote_transfer_started':False,'replay_started':False,'scientific_acceptance':False}
(R/'seed3407-full-cache-package.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
