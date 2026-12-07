"""Read-only complete official-train GT union verification; no subset fallback."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import sys
sys.path.insert(0,'/Users/lbin/transvision')
from transvision.models.event_track_v2x import v2v4real_ground_truth as gt
from tools.event_track_v2x.v2v4real_gt_oracle import SOURCE_HASHES,COMMIT
NEW_RECIPE='v2v4real-real-matrix-late-gt-native-vehicle-signed-extents-first-id-two-stage-roi-v2'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(parts,mapping_path,mapping_sha):
 if len(parts)!=8 or len({str(Path(x['path']).resolve()) for x in parts})!=8:raise ValueError('all eight distinct original volumes required')
 if sha(mapping_path)!=mapping_sha:raise ValueError('formal mapping SHA differs')
 mapping=json.loads(Path(mapping_path).read_bytes())['mapping'];expected={(x['sequence_id'],x['frame_id']):x['frame_index'] for x in mapping}
 if len(expected)!=len(mapping) or len(expected)!=7105 or len({s for s,k in expected})!=32:raise ValueError('complete 32-sequence 7105-pair formal train mapping required')
 seen={};receipts=set();bindings=[]
 for part in parts:
  root=Path(part['path']).resolve();pin=part['manifest_sha256']
  if sha(root/'manifest.json')!=pin:raise ValueError('manifest SHA differs')
  m=json.loads((root/'manifest.json').read_bytes());recipe=m.get('recipe')
  if recipe not in (gt.VEHICLE_GT_RECIPE,NEW_RECIPE):raise ValueError('unqualified GT recipe')
  old=gt.VEHICLE_GT_RECIPE
  try:
   gt.VEHICLE_GT_RECIPE=recipe
   m,frames=gt.load_vehicle_ground_truth(root,expected_manifest_sha256=pin)
  finally:gt.VEHICLE_GT_RECIPE=old
  if m['split']!='train' or m.get('test_payloads_read') is not False:raise ValueError('train-only GT required')
  if m.get('reference_commit')!=COMMIT or m.get('reference_source_sha256')!=SOURCE_HASHES:raise ValueError('original oracle binding differs')
  error=m.get('oracle_max_abs_corner_error_m')
  if not isinstance(error,(int,float)) or not math.isfinite(error) or not 0<=error<=1e-4 or m.get('oracle_corner_atol_m')!=1e-4 or m.get('oracle_all_ids_and_roi_match') is not True or m.get('oracle_compared_frames')!=len(frames):raise ValueError('complete original-tolerance oracle evidence required')
  if m['volume_receipt_sha256'] in receipts:raise ValueError('duplicate original volume')
  receipts.add(m['volume_receipt_sha256'])
  audits=[json.loads(l) for l in (root/'audit.jsonl').read_bytes().splitlines()]
  if len(audits)!=len(frames):raise ValueError('audit coverage differs')
  for f,a in zip(frames,audits):
   key=(f['sequence_id'],f['frame_key'])
   if key in seen or key not in expected or f['frame_ordinal']!=expected[key]:raise ValueError('duplicate or mismatched formal frame')
   if key!=(a.get('sequence_id'),a.get('frame_key')):raise ValueError('audit frame differs')
   seen[key]=f
  bindings.append({'path':str(root),'manifest_sha256':pin,'paired_frames':len(frames),'recipe':recipe})
 if set(seen)!=set(expected):raise ValueError('full official train coverage missing')
 return {'parts':bindings,'paired_frames':len(seen),'sequences':32,'GT_union_numeric_coverage_verified':True,'test_used':False,'merged_artifact_created':False,'resource_scan_accepted':False}
