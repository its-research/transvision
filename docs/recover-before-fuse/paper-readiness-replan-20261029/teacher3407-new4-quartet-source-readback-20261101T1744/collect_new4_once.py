"""First readback for four newly registered quartets; SHA only on112."""
from pathlib import Path
from clearml import Task
from clearml.backend_api.session import Session
import base64,datetime,json,subprocess,shlex
D=Path(__file__).absolute().parent
IDS=['0001','0005','0008','0032'];TASK='18abed2123c14d63ac411ec7ea6ba611'
REMOTE=r'''
import sys,json,urllib.request,hashlib,base64
p=json.load(sys.stdin)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
opener=urllib.request.build_opener(NoRedirect());records={}
for name,a in p['artifacts'].items():
 assert a['url'].startswith('http://10.100.34.118:8081/') and 0<a['bytes']<32*1024**2
 with opener.open(urllib.request.Request(a['url'],headers=p['headers']),timeout=90) as r:
  assert r.status==200;raw=r.read(a['bytes']+1)
 assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
 records[name]=dict(bytes=len(raw),sha256=a['sha256'],base64=base64.b64encode(raw).decode())
print(json.dumps(dict(records=records,all16_registered_SHA_passed_on112=True)))
'''
VERIFY=r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin);rows=[]
for name,v in p['records'].items():
 raw=base64.b64decode(v['base64'],validate=True);assert len(raw)==v['bytes'] and hashlib.sha256(raw).hexdigest()==v['sha256']
for sid in p['sequences']:
 read=lambda prefix:json.loads(base64.b64decode(p['records'][prefix+'-'+sid]['base64']))
 r,e,c=read('independent-targets'),read('execution'),read('process');assert r['sequence_id']==e['sequence']==sid and c['exit_code']==0 and c['automatic_retry'] is False and e['failure'] is None and e['automatic_retry'] is False
 rows.append(dict(sequence=sid,events=r['events'],labels=r['numeric']['labels'],factors=r['original_factors']['rows'],child_wall_seconds=e['wall_seconds']))
print(json.dumps(dict(saved16_files_streamed_back_and_SHA_verified_on112=True,records=rows,original30_source_conditions_not_yet_applied=True,full_teacher_qualified=False)))
'''
def call(code,payload):
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=240)
 if r.returncode:raise RuntimeError(r.stderr)
 return json.loads(r.stdout)
marker=D/'first-readback-start.json';assert not marker.exists()
t=Task.get_task(task_id=TASK);t.reload();keys=[prefix+'-'+sid for sid in IDS for prefix in ('execution','independent-targets','log','process')];arts={k:dict(url=t.artifacts[k].url,bytes=t.artifacts[k].size,sha256=t.artifacts[k].hash) for k in keys}
with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=TASK,sequences=IDS,artifacts=arts,automatic_retry=False),f,indent=2)
try:
 data=call(REMOTE,dict(artifacts=arts,headers=Session().add_auth_headers({'Accept-Encoding':'identity'})));(D/'readback').mkdir()
 for name,v in data['records'].items():
  with (D/'readback'/name).open('xb') as f:f.write(base64.b64decode(v['base64'],validate=True))
 for name,v in data['records'].items():v['base64']=base64.b64encode((D/'readback'/name).read_bytes()).decode()
 proof=call(VERIFY,dict(data,sequences=IDS));t.reload()
 for name,r in arts.items():assert t.artifacts[name].hash==r['sha256'] and t.artifacts[name].size==r['bytes']
 proof.update(task_id=TASK,sequences=IDS,artifacts=arts,at=datetime.datetime.now().astimezone().isoformat(),credentials_saved=False,Mac_SHA_performed=False)
 with (D/'16-artifact-complete-SHA-readback.json').open('x') as f:json.dump(proof,f,indent=2)
 print(json.dumps({k:v for k,v in proof.items() if k!='artifacts'}))
except BaseException as e:
 with (D/'first-readback-failure.json').open('x') as f:json.dump(dict(type=type(e).__name__,error=str(e),automatic_retry=False),f,indent=2)
 raise
