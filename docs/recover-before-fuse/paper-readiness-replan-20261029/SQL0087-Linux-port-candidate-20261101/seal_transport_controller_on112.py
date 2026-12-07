"""Compile/hash the byte-only transport controller on112 without executing it."""
from pathlib import Path
import json,subprocess,base64,shlex
D=Path(__file__).absolute().parent
source=(D/'control_approved_SQL0087_linux_once.py').read_bytes()
remote="import sys,json,base64,hashlib;p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True);compile(raw,'control_approved_SQL0087_linux_once.py','exec');print(json.dumps(dict(controller_bytes=len(raw),controller_SHA256=hashlib.sha256(raw).hexdigest(),compiled_on112=True,controller_not_executed=True,numeric_attempt_consumed=False,Mac_computation=False)))"
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(source=base64.b64encode(source).decode())),capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
with (D/'transport-controller-SHA-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
