"""Metadata-byte readback only; all hashing remains on112."""
from pathlib import Path
import subprocess,json,shlex,base64
P=Path(__file__).absolute().parent
remote_path='/home/lbin/rbf-independent-native-20261011/three-existing-native-training-receipt-reconciliation-20261101.json'
expected='12524b8a7f1e1b22d5a19c507d65cdcca11cbd143c2fae3c68337cc73d84f270'
code="from pathlib import Path;import hashlib,base64,json;p=Path("+repr(remote_path)+");b=p.read_bytes();assert hashlib.sha256(b).hexdigest()=="+repr(expected)+";print(json.dumps(dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode())))"
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
d=json.loads(r.stdout);out=P/'V2V-existing-native-training-receipt-proof-readback-20261101';out.mkdir()
with (out/'original-remote-reconciliation.json').open('xb') as f:f.write(base64.b64decode(d.pop('data'),validate=True))
d['data']=base64.b64encode((out/'original-remote-reconciliation.json').read_bytes()).decode()
verify="import sys,json,hashlib,base64;p=json.load(sys.stdin);b=base64.b64decode(p['data'],validate=True);assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'];print(json.dumps(dict(all_saved_metadata_bytes_SHA_rechecked_on112=True,bytes=len(b),sha256=p['sha256'],Mac_computation=False,new_training_or_forward=False)))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(d),capture_output=True,text=True,timeout=30);assert v.returncode==0,v.stderr
with (out/'complete-metadata-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
print(v.stdout)
