"""Validate existing112 source bytes; Mac transports only frozen metadata."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
remote=r'''
import sys,json,base64,hashlib,pathlib,datetime
p=json.load(sys.stdin);b=base64.b64decode(p['binding'],validate=True);r=base64.b64decode(p['receipt'],validate=True)
assert hashlib.sha256(b).hexdigest()=='5764959feca71163f125178e1eb356d3dd2da6aeeb5d1582b5e6614a8500aa34'
assert hashlib.sha256(r).hexdigest()=='e89fe94e7e40fb211818ecdfdb959420ccfb3bc36e634131213ed9b4ea22fcbc'
binding=json.loads(b);receipt=json.loads(r);root=pathlib.Path('/home/lbin/rbf-v2v-raw-context-20261024T000143')
assert binding['seed']==1337 and receipt['complete81_independent_join_passed'] is True and len(receipt['files'])==171
records=[];missing=[];bad=[]
def check(path,size,sha,canonical,scope):
 assert path.is_relative_to(root)
 if not path.is_file():missing.append(dict(path=str(path),scope=scope));return
 st=path.stat();h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 end=path.stat();stable=(st.st_ino,st.st_size,st.st_mtime_ns)==(end.st_ino,end.st_size,end.st_mtime_ns)
 if st.st_size!=size or h.hexdigest()!=sha or not stable:bad.append(dict(path=str(path),scope=scope,bytes=st.st_size,sha256=h.hexdigest(),stable=stable));return
 records.append(dict(path=str(path),canonical=canonical,bytes=size,sha256=sha,scope=scope))
for name,item in binding['source_members'].items():
 rel=pathlib.Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 canonical=str(pathlib.Path(binding['cache_root']).parent/rel)
 check(root/'seed1337'/'cache'/rel,item['bytes'],item['sha256'],canonical,'original_seed1337_source_cache')
for name,item in receipt['files'].items():
 check(pathlib.Path(item['source_path']),item['bytes'],item['sha256'],str(pathlib.Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/full81-collected-20261024T0134')/name),'original_full81_raw_report_collection')
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),all_existing_source_bytes_verified=not missing and not bad,checked_files=len(records),checked_bytes=sum(x['bytes'] for x in records),cache_files=sum(x['scope']=='original_seed1337_source_cache' for x in records),full81_report_files=sum(x['scope']=='original_full81_raw_report_collection' for x in records),records=records,missing=missing,mismatches=bad,new_payload_copies_created=0,new_Mac_dataset_transfer=False,new_numeric_or_model_executed=False,original_source_paths_not_modified=True)
out=root/'unit6-existing-source-reuse-audit-nested-cache-20261101.json';assert not out.exists();raw=(json.dumps(proof,indent=2)+'\n').encode();out.write_bytes(raw)
summary={k:v for k,v in proof.items() if k not in ['records','missing','mismatches']};summary.update(missing_count=len(missing),mismatch_count=len(bad),original_source_files_not_moved=True,remote_full_proof=str(out),remote_full_proof_bytes=len(raw),remote_full_proof_SHA256=hashlib.sha256(raw).hexdigest());print(json.dumps(summary))
'''
payload=dict(binding=base64.b64encode((V/'bound-inputs-local-plan/seed1337/input-binding.json').read_bytes()).decode(),receipt=base64.b64encode((V/'full81-collected-20261024T0134/collection-receipt.json').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=120)
with (D/'unit6-existing112-source-reuse-nested-cache-audit-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,numeric_or_model=False),f,indent=2)
assert r.returncode==0,r.stderr
with (D/'unit6-existing112-source-reuse-nested-cache-audit.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
