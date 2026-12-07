from pathlib import Path
import json,hashlib,datetime
R=Path('/Volumes/Data/test/recover-before-fuse');results=[]
for seed in [1337,3407]:
 p=R/f'artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed{seed}/byte-readback-receipt.json';d=json.loads(p.read_bytes());root=Path(d['cache_root']);meta=R/f'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed{seed}/metadata.jsonl';files={}
 assert hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()==d['manifest_sha256']
 for line in meta.open():
  e=json.loads(line)['manifest_entry']
  for field in ('metadata','arrays'):
   s=e[field];rel=Path(s['path']);assert not rel.is_absolute() and '..' not in rel.parts;f=root/rel;assert not f.is_symlink() and f.resolve().is_relative_to(root.resolve());assert str(f) not in files or files[str(f)]==s;files[str(f)]=s
 size=0
 for i,(name,s) in enumerate(files.items()):
  raw=Path(name).read_bytes();assert len(raw)==s['bytes'];assert hashlib.sha256(raw).hexdigest()==s['sha256'],name;size+=len(raw)
  if i%10000==0:print(seed,i,len(files),flush=True)
 results.append({'seed':seed,'files':len(files),'bytes':size,'all_member_SHA_pass':True,'manifest_SHA':d['manifest_sha256'],'receipt_SHA':hashlib.sha256(p.read_bytes()).hexdigest(),'metadata_SHA':hashlib.sha256(meta.read_bytes()).hexdigest()})
record={'verified_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_SHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'seeds':results,'remote_readback':False,'teacher_targets_accepted':False,'scope':'Complete original cache member byte readback only; no teacher replay or numerical target verification'}
Path('docs/recover-before-fuse/teacher-authorized-restart-20261011/independent-target-cache-full-byte-readback-current.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)
