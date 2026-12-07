from pathlib import Path
import argparse,json,base64,subprocess,shlex
p=argparse.ArgumentParser();p.add_argument('--attempt',choices=['old','retry'],required=True);a=p.parse_args();B=Path('/Volumes/Data/test/recover-before-fuse')
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib
mode=json.load(sys.stdin)['attempt'];assert mode in ['old','retry']
root=Path('/home/lbin/rbf-seed-resource-scan-real-module-preflight-20261102' if mode=='old' else '/home/lbin/rbf-seed-resource-scan-offline-import-retry-20261102')
if not (root/'execution.json').is_file():print(json.dumps(dict(held=True,terminal_execution_report_absent=True)));raise SystemExit(0)
rows=[]
for name in (['execution.json','source-manifest.json'] if mode=='old' else ['execution.json','authorization.json','pip.stdout.log','pip.stderr.log']):
 q=root/name
 if not q.exists():continue
 assert not q.is_symlink();before=q.stat();assert before.st_size<=4*1024**2;b=q.read_bytes();after=q.stat();assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
 rows.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(held=False,files=rows,source_root=str(root),model_or_data_bodies_read=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],input=json.dumps(dict(attempt=a.attempt)),text=True,capture_output=True);assert r.returncode==0,r.stderr;v=json.loads(r.stdout)
if v['held']:print(json.dumps(v));raise SystemExit(0)
out=B/('seed-resource-scan-module-import-'+a.attempt+'-readback-20261102');out.mkdir(exist_ok=False)
for row in v['files']:
 assert Path(row['name']).name==row['name'];q=out/row['name'];q.write_bytes(base64.b64decode(row['data'],validate=True));row['data']=base64.b64encode(q.read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin)\nfor row in p['files']:\n b=base64.b64decode(row['data'],validate=True);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']\nprint(json.dumps(dict(saved_files_full_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(v),text=True,capture_output=True);assert r.returncode==0,r.stderr;(out/'saved-full-SHA-on112.json').write_text(r.stdout+'\n');print(json.dumps(dict(output=str(out),proof=json.loads(r.stdout),scientific_acceptance=False)))
