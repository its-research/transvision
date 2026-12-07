"""Read-only full six-cohort original raw-seven/cache byte comparison."""
import hashlib,io,json,tarfile
from pathlib import Path
import numpy as np
ROOT=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def pin(p,h):
 b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h,str(p);return b
results=[]
for split in ['train','official_test']:
 for seed in [1337,2027,3407]:
  root=ROOT/f'{split}-seed{seed}';receipt=json.loads((root/'cache-raw-bridge-receipt.json').read_bytes());inputs=receipt['input_sha256'];idx=next(Path(p) for p in inputs if Path(p).name=='native-feature-index');arc=next(Path(p) for p in inputs if Path(p).name=='native-features');raw={x['payload']:x for x in map(json.loads,pin(idx,inputs[str(idx)]).splitlines())};assert sha(arc)==inputs[str(arc)]
  m=json.loads(pin(root/'cache/manifest.json',receipt['cache_sha256']));cache={}
  for f in m['frames']:
   meta=json.loads(pin(root/'cache'/f['metadata']['path'],f['metadata']['sha256']));assert meta['raw_arrays_sha256'] not in cache;cache[meta['raw_arrays_sha256']]=(f,meta)
  seen=set();detections=0
  with tarfile.open(arc,'r|*') as tar:
   for member in tar:
    if member.name not in raw:continue
    assert member.isfile() and member.name not in seen and member.size<=4*1024*1024;seen.add(member.name);row=raw[member.name];b=tar.extractfile(member).read();assert hashlib.sha256(b).hexdigest()==row['payload_sha256'];f,meta=cache[row['payload_sha256']];assert meta['raw_metadata_sha256']==hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    cb=pin(root/'cache'/f['arrays']['path'],f['arrays']['sha256'])
    with np.load(io.BytesIO(b),allow_pickle=False) as a,np.load(io.BytesIO(cb),allow_pickle=False) as c:
     x=a['states_source_legacy7'];y=c['states'];assert x.shape==(f['detections'],7) and y.shape==(f['detections'],9) and x.dtype==y.dtype and x.tobytes()==y[:,:7].tobytes();detections+=len(x)
  assert seen==set(raw) and len(seen)==len(cache)==len(m['frames']) and detections==m['detection_count'];v=dict(seed=seed,split=split,frames=len(seen),detections=detections,original_seven_state_bytes_equal=True,raw_archive_sha256=inputs[str(arc)],cache_manifest_sha256=receipt['cache_sha256']);results.append(v);print(json.dumps(v),flush=True)
out=Path(__file__).with_name('raw-seven-state-full-byte-readback-20261012.json');assert not out.exists();out.write_text(json.dumps(dict(status='passed',cohorts=results,reader_sha256=sha(Path(__file__)),scope='raw seven-state preservation only; not detector numeric reconstruction or world transform acceptance',tracking_accepted=False),indent=2)+'\n')
