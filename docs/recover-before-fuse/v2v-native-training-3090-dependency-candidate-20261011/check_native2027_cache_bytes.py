"""Full manifest-bound cache payload readback; no scientific replay."""
import datetime, hashlib, json
from pathlib import Path
R=Path(__file__).resolve().parent
base=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
up=R/'native2027-train-test-upstream-compatibility.json'
u=up.read_bytes(); rows=[]
for binding in json.loads(u)['splits']:
 root=base/(binding['split']+'-seed2027')/'cache'
 raw=(root/'manifest.json').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==binding['manifest_sha256']
 m=json.loads(raw); seen=set(); total=0; empty=0
 for frame in m['frames']:
  empty+=int(frame['detections']==0)
  for kind in ('metadata','arrays'):
   spec=frame[kind]; p=root/spec['path']
   assert p.resolve().is_relative_to(root.resolve()) and spec['path'] not in seen
   seen.add(spec['path']); h=hashlib.sha256(); n=0
   with p.open('rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk); n+=len(chunk)
   assert n==spec['bytes'] and h.hexdigest()==spec['sha256'],str(p)
   total+=n
 rows.append(dict(split=binding['split'],manifest_sha256=binding['manifest_sha256'],frames=len(m['frames']),files=len(seen),empty_frames=empty,payload_bytes=total,all_payload_sizes_and_sha256_verified=True))
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2027,upstream_receipt_sha256=hashlib.sha256(u).hexdigest(),splits=rows,array_semantics_recomputed=False,full_replay_accepted=False)
(R/'native2027-full-cache-byte-readback.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
