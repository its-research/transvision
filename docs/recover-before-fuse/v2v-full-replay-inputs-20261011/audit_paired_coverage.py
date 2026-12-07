"""Audit full metadata support; does not invent network arrivals or launch replay."""
import hashlib,json,datetime
from pathlib import Path
from collections import defaultdict
OUT=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
PINS={'train':('e2223b7b47efe9e2e26d508cf4f0f8dc2d3a2a9386607d125bf00bfd1ddefa50',14210,32),'official_test':('901ce50208291bfc3b5753484a775890e65e8fed02ee2d87bd30a5da8e3479ec',3986,9)}
def sha(b):return hashlib.sha256(b).hexdigest()
results=[]
for split,(pin,n,ns) in PINS.items():
 root=BASE/f'{split}-seed1337/cache';raw=(root/'manifest.json').read_bytes();assert sha(raw)==pin
 manifest=json.loads(raw);assert len(manifest['frames'])==n
 pairs=defaultdict(dict)
 for entry in manifest['frames']:
  record=entry['metadata'];p=(root/record['path']).resolve();assert p.is_relative_to(root.resolve())
  b=p.read_bytes();assert sha(b)==record['sha256'] and len(b)==record['bytes']
  m=json.loads(b);assert m['dataset_split']==split
  key=(m['sequence_id'],m['frame_id']);side=m['side']
  assert side in ('vehicle-side','infrastructure-side') and side not in pairs[key]
  assert type(m['box_reference_timestamp_us']) is int and m['box_reference_timestamp_us']>=0
  assert m['source_image_timestamp_us']==m['box_reference_timestamp_us']
  pairs[key][side]={'reference_us':m['box_reference_timestamp_us'],'frame_sha256':entry['frame_sha256'],'metadata_sha256':record['sha256'],'detections':entry['detections']}
 sequences=defaultdict(list);rows=[]
 for (sid,frame),sides in sorted(pairs.items()):
  assert set(sides)=={'vehicle-side','infrastructure-side'}
  t=sides['vehicle-side']['reference_us'];assert sides['infrastructure-side']['reference_us']==t
  sequences[sid].append(t)
  rows.append({'sequence_id':sid,'frame_id':frame,'reference_us':t,'sources':sides})
 assert len(sequences)==ns and len(rows)*2==n
 for ts in sequences.values():assert ts==list(range(0,len(ts)*100000,100000))
 data=b''.join((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode() for r in rows)
 path=OUT/f'{split}-seed1337-paired-support.jsonl';path.write_bytes(data)
 results.append({'split':split,'manifest_sha256':pin,'source_frames':n,'paired_frames':len(rows),'sequences':ns,'all_metadata_bytes_verified':True,'nominal_10hz_contiguous':True,'source_arrays_rehashed':False,'paired_support_path':str(path),'paired_support_sha256':sha(data),'zero_detection_source_frames':sum(v['detections']==0 for x in pairs.values() for v in x.values())})
receipt={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'producer_sha256':sha(Path(__file__).read_bytes()),'seed':1337,'splits':results,'ground_truth_read':False,'network_arrival_schedule_defined':False,'formal_replay_configuration_bound':False,'ready_to_launch':False,'scientific_acceptance':False,'remaining':['Bind original network-arrival and decision-time contract','Bind exclusive backend configuration and resource contract','Transport and verify complete cache arrays before execution']}
(OUT/'paired-support-audit.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
