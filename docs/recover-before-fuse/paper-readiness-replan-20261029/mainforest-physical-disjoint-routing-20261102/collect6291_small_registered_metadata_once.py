from pathlib import Path
import json,base64,subprocess,shlex
from clearml import Task
from clearml.backend_api.session import Session
B=Path('/Volumes/Data/test/recover-before-fuse');t=Task.get_task(task_id='6291e52825e245a08c9a113fd80d1707');t.reload();assert str(t.status)=='failed' and t.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
expected={'attempt-preservation-readback','bootstrap-result','execution-request','namespace-readback','original-gates-materialization','resources','storage-routing'};assert set(t.artifacts)==expected|{'attempt-preservation'}
rows=[dict(name=n,url=a.url,bytes=a.size,sha256=a.hash) for n,a in t.artifacts.items() if n in expected];assert all(0<x['bytes']<1024**2 for x in rows)
payload=dict(task=t.id,script=base64.b64encode(t.data.script.diff.encode()).decode(),headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),artifacts=rows)
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,urllib.request
p=json.load(sys.stdin);assert p['task']=='6291e52825e245a08c9a113fd80d1707';assert hashlib.sha256(base64.b64decode(p['script'],validate=True)).hexdigest()=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
root=Path('/home/lbin/rbf-mainforest6291-small-registered-metadata-readback-20261102');root.mkdir(exist_ok=False);files=[]
for a in p['artifacts']:
 assert a['url'].startswith('http://10.100.34.118:8081/') and Path(a['name']).name==a['name'] and 0<a['bytes']<1024**2
 with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(a['url'],headers=p['headers']),timeout=90) as response:
  assert response.status==200;raw=response.read(a['bytes']+1)
 assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256'];q=root/(a['name']+'.json');q.write_bytes(raw);files.append(dict(name=q.name,bytes=len(raw),sha256=a['sha256'],data=base64.b64encode(raw).decode()))
print(json.dumps(dict(files=files,full_large_archive_readback=False,large_archive_download_not_started=True,scientific_acceptance=False)))
'''
out=B/'mainforest2027-6291e528-small-metadata-readback-20261102';out.mkdir(exist_ok=False)
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],input=json.dumps(payload),text=True,capture_output=True)
(out/'transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;v=json.loads(r.stdout)
for row in v['files']:
 q=out/row['name'];q.write_bytes(base64.b64decode(row['data'],validate=True));row['data']=base64.b64encode(q.read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin)\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(seven_small_registered_files_full_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']],large_archive_readback=False)))"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(v),text=True,capture_output=True);assert r.returncode==0,r.stderr;(out/'saved-small-files-SHA-on112.json').write_text(r.stdout+'\n');print(json.dumps(dict(output=str(out),files=len(v['files']),full_large_archive_readback=False)))
