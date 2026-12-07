import pathlib,json,hashlib,datetime,io
import numpy as np
ROOT=pathlib.Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
def readpin(p,sha):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==sha,str(p);return b
rows=[]
for split in ['train','official_test']:
 for seed in [1337,2027,3407]:
  root=ROOT/f'{split}-seed{seed}';bridge=json.loads((root/'cache-raw-bridge-receipt.json').read_bytes());m=json.loads(readpin(root/'cache/manifest.json',bridge['cache_sha256']));c=json.loads(readpin(root/'contract/motion-contract.json',bridge['motion_contract_sha256']));mapping={x['raw_row_sha256']:x for x in c['frames']};seen=set();detections=0
  for f in m['frames']:
   meta=json.loads(readpin(root/'cache'/f['metadata']['path'],f['metadata']['sha256']));key=meta['raw_metadata_sha256'];assert key not in seen;seen.add(key);mrec=mapping[key]['arrays'];pb=readpin(root/'contract'/mrec['path'],mrec['sha256']);cb=readpin(root/'cache'/f['arrays']['path'],f['arrays']['sha256'])
   with np.load(io.BytesIO(pb),allow_pickle=False) as p,np.load(io.BytesIO(cb),allow_pickle=False) as z:
    v=p['velocity_source'];cov=p['covariances'];states=z['states'];stored=z['covariances'];n=f['detections'];assert states.shape==(n,9) and v.shape==(n,2) and cov.shape==stored.shape==(n,9,9)
    assert states.dtype==v.dtype and states[:,7:].tobytes()==v.tobytes();assert stored.dtype==cov.dtype and stored.tobytes()==cov.tobytes();assert np.isfinite(states).all() and np.isfinite(cov).all();detections+=n
  assert seen==set(mapping) and detections==m['detection_count'];row={'seed':seed,'split':split,'frames':len(seen),'detections':detections,'all_velocity_and_full_covariance_arrays_bitwise_equal':True,'full_payload_and_cache_array_SHA_verified':True};rows.append(row);print(json.dumps(row),flush=True)
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reader_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'cohorts':rows,'all_six_full_motion_cache_array_bindings_verified':True,'motion_fitting_recomputed':False,'tracking_replay_accepted':False,'A_K_complete':False}
pathlib.Path(__file__).with_name('motion-cache-full-array-binding-current.json').write_text(json.dumps(out,indent=2))
