from pathlib import Path
import argparse,json,subprocess,shlex,base64
H=Path(__file__).absolute().parent
p=argparse.ArgumentParser();p.add_argument('--authorization',type=Path,required=True);a=p.parse_args()
source=(H/'retry_module_import_remote.py').read_bytes();grant=json.loads(a.authorization.read_bytes())
code="import sys,json,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p['source'],validate=True);assert hashlib.sha256(b).hexdigest()==p['grant']['entry_SHA256'];exec(compile(b,'authorized-remote-import-retry','exec'),dict(__name__='__main__',GRANT=p['grant'],ENTRY_SHA=hashlib.sha256(b).hexdigest()))"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(dict(source=base64.b64encode(source).decode(),grant=grant)),text=True,capture_output=True)
with (H/'offline-import-retry-transport-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
value=json.loads(r.stdout)
with (H/'offline-import-retry-execution.json').open('x') as f:json.dump(value,f,indent=2)
print(json.dumps(value))
if value['exit']:raise SystemExit(value['exit'])
