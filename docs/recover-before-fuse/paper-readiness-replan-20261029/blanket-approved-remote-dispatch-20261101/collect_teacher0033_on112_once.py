"""Read registered0033 quartet; unchanged original30 report gates on112."""
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
import json,base64,shlex,subprocess,datetime
D=Path(__file__).absolute().parent
P=D.parent
E=P/'teacher3407-3090-optimized-restart-20261029/entry'
REMOTE=r'''
import sys,json,base64,hashlib,pathlib,tempfile,urllib.request,contextlib,io,runpy
p=json.load(sys.stdin)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
opener=urllib.request.build_opener(NoRedirect());records={}
root=pathlib.Path(tempfile.mkdtemp(prefix='rbf-teacher3407-0033-source-readback-'))
entry=root/'entry';entry.mkdir()
for n,b in p['entry'].items():
 assert pathlib.Path(n).name==n;(entry/n).write_bytes(base64.b64decode(b,validate=True))
checker=base64.b64decode(p['checker'],validate=True)
assert hashlib.sha256(checker).hexdigest()=='8098445cc6e63e14824ebafe2c423110d32d4ee96ae267ed2a19f6db636e59ba'
cp=root/'audit_registered_partial_targets.py';cp.write_bytes(checker)
for name,a in p['artifacts'].items():
 assert a['url'].startswith('http://10.100.34.118:8081/') and 0<a['bytes']<32*1024**2
 with opener.open(urllib.request.Request(a['url'],headers=p['headers']),timeout=90) as r:
  assert r.status==200;b=r.read(a['bytes']+1)
 assert len(b)==a['bytes'] and hashlib.sha256(b).hexdigest()==a['sha256']
 q=root/name;q.write_bytes(b)
 records[name]=dict(path=str(q),bytes=len(b),sha256=a['sha256'])
sp=root/'snapshot.json'
snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',task_id='18abed2123c14d63ac411ec7ea6ba611',final_completed_task_collection_still_required=True,full46_source_join_still_required=True,scientific_acceptance=False,sequences={'0033':dict(quartet_complete=True,reported_sequence_matches=True,child_reports_success=True)},downloaded=records)
sp.write_text(json.dumps(snapshot));sys.argv=[str(cp),'--snapshot',str(sp),'--output',str(root/'checked')]
buf=io.StringIO()
with contextlib.redirect_stdout(buf):runpy.run_path(str(cp),run_name='__main__')
proof=root/'checked/unchanged-original30-partial-source-check.json'
files=[]
for n,q in [(n,pathlib.Path(r['path'])) for n,r in records.items()]+[('unchanged-original30-partial-source-check.json',proof)]:
 b=q.read_bytes();files.append(dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(files=files,summary=json.loads(buf.getvalue()),remote_preserved_root=str(root),new_numeric_or_model_execution=False)))
'''
out=D/'teacher0033-readback';assert not out.exists()
t=Task.get_task(task_id='18abed2123c14d63ac411ec7ea6ba611');t.reload()
keys=[x+'-0033' for x in ['execution','independent-targets','process','log']]
artifacts={n:dict(url=t.artifacts[n].url,bytes=t.artifacts[n].size,sha256=t.artifacts[n].hash) for n in keys}
out.mkdir()
with (out/'first-attempt.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),artifacts=artifacts,automatic_retry=False),f,indent=2)
payload=dict(artifacts=artifacts,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),entry={q.name:base64.b64encode(q.read_bytes()).decode() for q in E.iterdir() if q.is_file() and q.suffix in ['.py','.json']},checker=base64.b64encode((P/'teacher3407-metadata-only-refresh-20261031T192040/audit_partial_remote_path_candidate.py').read_bytes()).decode())
try:
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
 assert r.returncode==0,r.stderr
 d=json.loads(r.stdout)
 for row in d['files']:
  with (out/row['name']).open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
  row['data']=base64.b64encode((out/row['name']).read_bytes()).decode()
 verify="import json,sys,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
 v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps(dict(files=d['files'])),capture_output=True,text=True,timeout=45);assert v.returncode==0,v.stderr
 t.reload()
 for n,a in artifacts.items():assert t.artifacts[n].hash==a['sha256'] and t.artifacts[n].size==a['bytes']
 with (out/'complete-SHA-readback.json').open('x') as f:f.write(v.stdout+'\n')
 with (out/'summary.json').open('x') as f:json.dump({k:v for k,v in d.items() if k!='files'},f,indent=2)
 print(json.dumps(d['summary']))
except BaseException as e:
 with (out/'failure.json').open('x') as f:json.dump(dict(error=str(e),automatic_retry=False),f)
 raise
