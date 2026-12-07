"""Compare all metadata-derived clock rows with hash-bound original projection rows."""
import json,hashlib,datetime
from pathlib import Path
R=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
sha=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((R/'paired-support-audit.json').read_bytes());results=[]
for s in a['splits']:
 root=B/f"{s['split']}-seed2027";raw=(root/'cache/manifest.json').read_bytes();assert sha(raw)==s['manifest_sha256'];m=json.loads(raw)
 receipt=json.loads((root/'cache-raw-bridge-receipt.json').read_bytes());assert receipt['cache_sha256']==s['manifest_sha256']
 projection_sha=m['producer']['projection_frames_sha256']
 paths=[Path(p) for p,h in receipt['input_sha256'].items() if h==projection_sha];assert len(paths)==1
 raw=paths[0].read_bytes();assert sha(raw)==projection_sha
 original={};mapping={}
 for line in raw.splitlines():
  p=json.loads(line);assert p['cav_id'] in ('0','1');side='vehicle-side' if p['cav_id']=='0' else 'infrastructure-side'
  key=(p['sequence_id'],side,p['frame_key']);assert key not in original
  assert type(p['frame_ordinal']) is int and p['frame_ordinal']>=0
  original[key]=p['frame_ordinal']
  pair=(p['sequence_id'],p['frame_key'])
  if pair in mapping:assert mapping[pair]==p['frame_ordinal']
  mapping[pair]=p['frame_ordinal']
 expected={};seen=set()
 for entry in m['frames']:
  b=(root/'cache'/entry['metadata']['path']).read_bytes();assert sha(b)==entry['metadata']['sha256'];v=json.loads(b)
  key=(v['sequence_id'],v['side'],v['frame_id']);assert key not in seen;seen.add(key)
  assert key in original and v['box_reference_timestamp_us']==original[key]*100000 and v['source_image_timestamp_us']==original[key]*100000
 assert seen==set(original) and len(seen)==s['source_frames']
 cp=R/f"{s['split']}-seed2027-clock-adapter.json";clock=json.loads(cp.read_bytes())
 assert {(v['sequence_id'],v['frame_id']):v['frame_index'] for v in clock['mapping']}==mapping
 results.append(dict(split=s['split'],source_frames=len(original),paired_frames=len(mapping),projection_path=str(paths[0]),projection_sha256=projection_sha,cache_manifest_sha256=s['manifest_sha256'],clock_adapter_sha256=sha(cp.read_bytes()),complete_exact_original_frame_identity_and_ordinal_match=True))
o=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),producer_sha256=sha(Path(__file__).read_bytes()),results=results,raw_original_frame_mapping_independently_bound=True,pointcloud_payload_rehashed=False,ground_truth_read=False,runtime_adapter_deployed=False,ready_to_launch=False,scientific_acceptance=False)
(R/'original-mapping-verification.json').write_text(json.dumps(o,indent=2)+'\n');print(json.dumps(o))
