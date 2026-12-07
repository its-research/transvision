import hashlib,io,json,tempfile,sys
from pathlib import Path
from datetime import datetime,timezone
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');sys.path.insert(0,str(p))
from receive_pinned_manifest_frame_candidate import receive_manifest
sha=lambda b:hashlib.sha256(b).hexdigest()
results=[]
with tempfile.TemporaryDirectory(dir='/private/tmp') as td:
 root=Path(td);raw=(p/'semantic-input-bundle-manifest-20261019.json').read_bytes()
 stream=io.BytesIO(raw+b'PAYLOAD');proof=receive_manifest(stream,root/'actual-manifest.json',expected_bytes=len(raw),expected_sha256=sha(raw));assert stream.read()==b'PAYLOAD';results.append('actual 16270303-byte metadata roundtrip leaves payload untouched')
 for name,data,pin,size in [('truncated',b'xy',sha(b'xyz'),3),('corrupt',b'xyq',sha(b'xyz'),3)]:
  try:receive_manifest(io.BytesIO(data),root/name,expected_bytes=size,expected_sha256=pin)
  except ValueError:assert (root/name).exists();results.append(name+' rejected and preserved')
  else:raise AssertionError(name)
 try:receive_manifest(io.BytesIO(raw),root/'actual-manifest.json',expected_bytes=len(raw),expected_sha256=sha(raw))
 except FileExistsError:assert (root/'actual-manifest.json').read_bytes()==raw;results.append('overwrite rejected')
 else:raise AssertionError('overwrite')
 (root/'link').symlink_to(root/'actual-manifest.json')
 try:receive_manifest(io.BytesIO(raw),root/'link',expected_bytes=len(raw),expected_sha256=sha(raw))
 except ValueError:results.append('symlink rejected')
 else:raise AssertionError('symlink')
 for value in [0,-1,True]:
  try:receive_manifest(io.BytesIO(b''),root/'invalid',expected_bytes=value,expected_sha256=sha(b''))
  except ValueError:results.append('invalid byte length rejected: '+repr(value))
  else:raise AssertionError(value)
record={'observed_at':datetime.now(timezone.utc).isoformat(),'controls':results,'passed':len(results),'actual_manifest_bytes':len(raw),'actual_manifest_sha256':sha(raw),'helper_sha256':sha((p/'receive_pinned_manifest_frame_candidate.py').read_bytes()),'network_accessed':False,'real_dependency_payload_transferred':False,'scientific_acceptance':False}
with (p/'semantic-manifest-frame-local-controls-20261019.json').open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record))
