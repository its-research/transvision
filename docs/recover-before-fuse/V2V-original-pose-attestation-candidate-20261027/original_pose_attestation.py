"""Candidate attestation of exact supplied source-matrix inverses; NOT a generic rigid-transform admission or evaluator integration."""
from pathlib import Path
import hashlib,json
import numpy as np
P=Path(__file__).resolve().parent
CONTRACT='v2v4real_literal_original_matrix_inverse_attestation_candidate_v1'
INVERSE_IDENTITY_ATOL=1e-10

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def key(row):
 if type(row.get('sequence_id')) is not str or type(row.get('frame_key')) is not str:raise ValueError('explicit original source frame required')
 return row['sequence_id'],row['frame_key']
class OriginalPoseAttestor:
 def __init__(self,pins_path,expected_pins_sha256):
  if sha(pins_path)!=expected_pins_sha256:raise ValueError('attestation source pins SHA differs')
  self.pins=json.loads(Path(pins_path).read_bytes());b=Path(self.pins['binding_path'])
  if sha(b)!=self.pins['binding_sha256']:raise ValueError('original sidecar binding changed')
  binding=json.loads(b.read_bytes());self.source_bindings=[(str(b),self.pins['binding_sha256'])]
  projection=Path(binding['projection']['path']);pose=Path(binding['sidecars']['world_to_ego.jsonl']['path']);mapping=Path(binding['sidecars']['frame_mapping.jsonl']['path'])
  for path,expected in [(projection,self.pins['projection_sha256']),(pose,self.pins['pose_sha256']),(mapping,self.pins['mapping_sha256'])]:
   if sha(path)!=expected:raise ValueError('original source/sidecar SHA differs')
   self.source_bindings.append((str(path),expected))
  self.records={};self.forward={};self.mapping={};self.inverse_identity_max_abs_error=0.;self.source_rotation_orthogonality_max_abs_error=0.
  with projection.open() as f:
   for line in f:
    row=json.loads(line)
    if row['is_ego']:
     k=key(row)
     if k in self.forward:raise ValueError('duplicate ego projection frame')
     self.forward[k]=row
  for path,target in [(pose,self.records),(mapping,self.mapping)]:
   with path.open() as f:
    for line in f:
     row=json.loads(line);k=key(row)
     if k in target:raise ValueError('duplicate original frame')
     target[k]=row
  if len(self.records)!=1993 or set(self.records)!=set(self.forward) or set(self.records)!=set(self.mapping):raise ValueError('complete original1993-frame linkage required')
  for k,row in self.records.items():
   source=self.forward[k];mapped=self.mapping[k]
   if row['ego_cav']!=str(source['cav_id']) or row['ego_cav']!=mapped['ego_cav'] or row['box_reference_timestamp_us']!=mapped['box_reference_timestamp_us'] or source['frame_ordinal']!=mapped['frame_ordinal'] or mapped['native_frame_index']!=mapped['frame_ordinal']:raise ValueError('original frame/ego/clock linkage differs')
   a=np.asarray(source['source_to_world'],dtype=np.float64);b=np.asarray(row['world_to_ego'],dtype=np.float64)
   if a.shape!=(4,4) or b.shape!=(4,4) or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.array_equal(a[3],[0,0,0,1]) or not np.array_equal(b[3],[0,0,0,1]) or np.linalg.det(a[:3,:3])<=0:raise ValueError('invalid original homogeneous orientation')
   error=max(float(np.max(np.abs(a@b-np.eye(4)))),float(np.max(np.abs(b@a-np.eye(4)))))
   if error>INVERSE_IDENTITY_ATOL:raise ValueError('original forward/inverse identity mismatch')
   self.inverse_identity_max_abs_error=max(self.inverse_identity_max_abs_error,error);self.source_rotation_orthogonality_max_abs_error=max(self.source_rotation_orthogonality_max_abs_error,float(np.max(np.abs(a[:3,:3].T@a[:3,:3]-np.eye(3)))))
 def require_record(self,row,*,contract):
  if contract!=CONTRACT:raise ValueError('explicit original-source attestation contract required')
  k=key(row)
  if k not in self.records or canonical(row)!=canonical(self.records[k]):raise ValueError('pose/identity differs from exact original record')
  # Return a copy of original matrix values. Never normalize, orthogonalize, interpolate, or change them.
  return np.array(self.records[k]['world_to_ego'],dtype=np.float64,copy=True)
 def recheck_sources(self):
  for path,expected in self.source_bindings:
   if sha(path)!=expected:raise ValueError('attested source changed')
  return True
