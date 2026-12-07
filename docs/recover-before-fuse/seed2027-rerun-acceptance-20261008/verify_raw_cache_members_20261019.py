from pathlib import Path
import json,hashlib,time
from datetime import datetime,timezone
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');a=json.loads((p/'semantic-oracle-source-and-dependency-audit-20261019.json').read_bytes());root=Path(a['original_cache_root']);raw=(root/'manifest.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['original_cache_manifest_sha256'];m=json.loads(raw);c=json.loads((p/'sequential-rank-execution-contract-v3-20261019.json').read_bytes());byseq={s:r['rank'] for r in c['ranks'] for s in r['expected_sequences']};counts={i:{'files':0,'bytes':0} for i in range(8)};seen=set();start=time.monotonic()
for i,frame in enumerate(m['frames']):
 for key in ('arrays','metadata'):
  spec=frame[key];rel=Path(spec['path']);assert not rel.is_absolute() and '..' not in rel.parts and str(rel) not in seen;seen.add(str(rel));f=root/rel;assert not f.is_symlink() and f.resolve().is_relative_to(root.resolve());b=f.read_bytes();assert len(b)==spec['bytes'] and hashlib.sha256(b).hexdigest()==spec['sha256'],str(f);r=byseq[rel.parts[2]];counts[r]['files']+=1;counts[r]['bytes']+=len(b)
 if (i+1)%2000==0:print(json.dumps({'frames_verified':i+1,'total_frames':len(m['frames']),'elapsed_seconds':time.monotonic()-start}),flush=True)
assert len(m['frames'])==m['frame_count']==16338
v=dict(checked_at=datetime.now(timezone.utc).isoformat(),root=str(root),manifest_sha256=hashlib.sha256(raw).hexdigest(),frames=len(m['frames']),files=len(seen),bytes=sum(x['bytes'] for x in counts.values()),per_rank=counts,all_manifest_member_bytes_verified=True,elapsed_seconds=time.monotonic()-start,remote_transfer_completed=False,semantic_acceptance=False)
out=p/'raw-cache-member-byte-readback-20261019.json'
with out.open('x') as f:json.dump(v,f,indent=2)
print(json.dumps(v))
