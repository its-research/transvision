from pathlib import Path
import json,base64,subprocess,shlex
from clearml import Task
from clearml.backend_api.session import Session
B=Path('/Volumes/Data/test/recover-before-fuse');t=Task.get_task(task_id='6291e52825e245a08c9a113fd80d1707');t.reload();assert str(t.status)=='failed';a=t.artifacts['attempt-preservation'];assert a.size==35727575040 and a.hash=='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
payload=dict(url=a.url,bytes=a.size,sha256=a.hash,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}))
code=r'''
from pathlib import Path
import sys,json,base64,hashlib,urllib.request,re,importlib.util,time
p=json.load(sys.stdin);assert p['url'].startswith('http://10.100.34.118:8081/') and p['bytes']==35727575040 and p['sha256']=='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
root=Path('/home/lbin/rbf-mainforest6291-registered-tar-metadata-range-20261102');entry=root/'range_tar_metadata_reader_v2.py';assert hashlib.sha256(entry.read_bytes()).hexdigest()=='1e2a6dda644c206acbfe1104ac65a9223bfeee819455c5aadc7fcbf1e90120e0'
index_path=Path('/home/lbin/rbf-mainforest6291-small-registered-metadata-readback-20261102/attempt-preservation-readback.json');raw=index_path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='6e673e34ce6286aefa17fb4d77f31acd3d85663bc4017b819362b4ffa5dd40ec';registered=json.loads(raw);assert registered['archive_bytes']==p['bytes'] and registered['archive_sha256']==p['sha256'];index={r['name']:r for r in registered['members']};assert len(index)==len(registered['members'])
selected={name for name in index if name in ['pipeline-exception.json','pipeline-terminal.json','ranks/coordination-result.json'] or (name.startswith('ranks/rank') and name.endswith(('stderr.log','terminal.json')))}
with (root/'actual-range-read-start.json').open('x') as f:json.dump(dict(registered_archive_bytes=p['bytes'],selected=sorted(selected),whole_archive_SHA_will_not_be_verified=True,automatic_retry=False),f)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
opener=urllib.request.build_opener(NoRedirect());etag={}
def fetch(lo,hi):
 headers=dict(p['headers'],Range=f'bytes={lo}-{hi}')
 with opener.open(urllib.request.Request(p['url'],headers=headers),timeout=30) as response:
  assert response.status==206,'server must honor Range; whole archive fallback forbidden'
  m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''));assert m and tuple(map(int,m.groups()))==(lo,hi,p['bytes'])
  assert response.headers.get('Content-Encoding','identity')=='identity'
  value=response.headers.get('ETag')
  if 'value' not in etag:etag['value']=value
  else:assert etag['value']==value
  b=response.read(hi-lo+2);assert len(b)==hi-lo+1;return b
spec=importlib.util.spec_from_file_location('registered_tar_metadata',entry);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader);start=time.monotonic()
try:files,proof=reader.read_selected(p['bytes'],fetch,index,selected)
except BaseException as exc:
 (root/'range-read-failure.json').write_text(json.dumps(dict(error_type=type(exc).__name__,error=str(exc),automatic_retry=False,whole_archive_SHA_verified=False),indent=2)+'\n');raise
rows=[]
for name,b in files.items():
 q=root/'selected'/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b);rows.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
result=dict(proof=proof,elapsed_seconds=time.monotonic()-start,archive_etag=etag.get('value'),large_archive_saved=False,unselected_SQLite_bodies_read=False,full_archive_SHA_verified=False,scientific_acceptance=False,automatic_retry=False)
(root/'range-read-proof.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(report=result,files=rows)))
'''
out=B/'mainforest2027-6291e528-selected-failure-metadata-20261102';out.mkdir(exist_ok=False)
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True)
(out/'transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;v=json.loads(r.stdout)
for row in v['files']:
 rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts;q=out/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(base64.b64decode(row['data'],validate=True));row['data']=base64.b64encode(q.read_bytes()).decode()
verify="import sys,json,base64,hashlib;p=json.load(sys.stdin)\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_selected_saved_members_SHA_on112_passed=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']],whole_archive_readback=False)))"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(v),text=True,capture_output=True);assert r.returncode==0,r.stderr;(out/'saved-selected-members-SHA-on112.json').write_text(r.stdout+'\n');(out/'range-read-proof.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(dict(output=str(out),files=len(v['files']),report=v['report'])))
