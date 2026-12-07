import sys,json,hashlib
from pathlib import Path
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');base=Path('/Volumes/Data/test/recover-before-fuse');reads=set()
def audit(event,args):
 if event=='open' and isinstance(args[0],str):
  f=Path(args[0])
  if f.is_absolute() and f.is_relative_to(base) and f.is_file():reads.add(f)
sys.addaudithook(audit)
f=base/'source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004';sys.path.insert(0,str(f));from final_cache203 import CacheAdmission
admission=CacheAdmission(2027,base/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint')
# Explicit production dependency enumeration, not a claim that initialization
# touches all eventual raw frame payloads.
cache=admission.root;manifest=json.loads((cache/'manifest.json').read_bytes());reads.add(cache/'manifest.json')
for frame in manifest['frames']:
 for key in ('arrays','metadata'):reads.add(cache/frame[key]['path'])
# Bytecode is interpreter-generated, not admitted source; source is frozen separately.
paths=sorted(x for x in reads if x.suffix!='.pyc' and 'source-freezes' not in x.parts)
rows=[]
for path in paths:
 h=hashlib.sha256();size=0
 with path.open('rb') as s:
  for b in iter(lambda:s.read(1048576),b''):h.update(b);size+=len(b)
 rows.append(dict(original_path=str(path),bundle_relative_path=str(path.relative_to(base)),bytes=size,sha256=h.hexdigest()))
v=dict(kind='seed2027_semantic_original_namespace_manifest',files=rows,total_bytes=sum(x['bytes'] for x in rows),includes_raw_cache_all_frames=True,metadata_discovery='actual CacheAdmission open audit plus explicit raw frame members',source_freezes_separate=True,remote_transfer_completed=False,semantic_acceptance=False)
out=p/'semantic-input-bundle-manifest-20261019.json'
with out.open('x') as s:json.dump(v,s,indent=2)
print(json.dumps(dict(files=len(rows),bytes=v['total_bytes'],metadata_files=len(rows)-32676,semantic_acceptance=False)))
