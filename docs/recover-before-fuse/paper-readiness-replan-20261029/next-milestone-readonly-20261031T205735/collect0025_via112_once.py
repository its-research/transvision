from pathlib import Path
import base64,datetime,json,shlex,subprocess
from clearml import Task
from clearml.backend_api.session import Session
D=Path(__file__).resolve().parent
TASK='18abed2123c14d63ac411ec7ea6ba611'
KEYS=['execution-0025','independent-targets-0025','log-0025','process-0025']
REMOTE=r'''
import sys,json,urllib.request,hashlib,base64
p=json.load(sys.stdin)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*a,**k):return None
opener=urllib.request.build_opener(NoRedirect());result={}
for name,a in p['artifacts'].items():
 assert a['url'].startswith('http://10.100.34.118:8081/') and 0<a['bytes']<16*1024**2
 req=urllib.request.Request(a['url'],headers=p['headers'])
 with opener.open(req,timeout=90) as r:
  assert r.status==200;raw=r.read(a['bytes']+1)
 assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
 result[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
print(json.dumps(dict(records=result,all_four_registered_SHA_passed_on112=True)))
'''
VERIFY=r'''
import sys,json,hashlib,base64
p=json.load(sys.stdin)
for name,a in p['records'].items():
 raw=base64.b64decode(a['base64'],validate=True)
 assert len(raw)==a['bytes'] and hashlib.sha256(raw).hexdigest()==a['sha256']
r=json.loads(base64.b64decode(p['records']['independent-targets-0025']['base64']));e=json.loads(base64.b64decode(p['records']['execution-0025']['base64']));c=json.loads(base64.b64decode(p['records']['process-0025']['base64']))
assert c['exit_code']==0 and e['failure'] is None and e['sequence']=='0025' and r['sequence_id']=='0025'
print(json.dumps(dict(saved_bytes_streamed_back_to112_SHA_passed=True,sequence='0025',events=r['events'],labels=r['numeric']['labels'],factor_rows=r['original_factors']['rows'],execution_wall_seconds=e['wall_seconds'],numeric_wall_seconds=r['numeric']['elapsed_seconds'],trajectory_wall_seconds=r['trajectory']['elapsed_seconds'],original30_source_gates_not_yet_applied=True,full46_accepted=False,priority_training_admitted=False)))
'''
def call(code,payload):
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True,timeout=150)
 assert r.returncode==0,'Remote read/check failed; preserve evidence and do not retry: '+r.stderr
 return json.loads(r.stdout)
assert not (D/'collection-attempt-start.json').exists(),'Preserve the first attempt'
t=Task.get_task(task_id=TASK);t.reload();art={k:dict(url=t.artifacts[k].url,bytes=t.artifacts[k].size,sha256=t.artifacts[k].hash) for k in KEYS}
(D/'collection-attempt-start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=TASK,artifacts=art,Mac_SHA_or_numeric_work=False),indent=2)+'\n')
try:
 result=call(REMOTE,dict(artifacts=art,headers=Session().add_auth_headers({'Accept-Encoding':'identity'})))
 (D/'readback').mkdir()
 for name,a in result['records'].items():(D/'readback'/name).write_bytes(base64.b64decode(a['base64'],validate=True))
 # Verify the bytes actually saved on Mac by streaming them back to112.
 for name,a in result['records'].items():a['base64']=base64.b64encode((D/'readback'/name).read_bytes()).decode()
 proof=call(VERIFY,result)
 t.reload()
 for name,a in art.items():assert t.artifacts[name].hash==a['sha256'] and t.artifacts[name].size==a['bytes']
 proof.update(at=datetime.datetime.now().astimezone().isoformat(),task_id=TASK,artifacts=art,all_four_registered_SHA_passed_on112=True,Mac_SHA_or_numeric_work=False,new_model_or_oracle_execution=False)
 (D/'0025-four-artifact-remote-SHA-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
except BaseException as e:
 (D/'collection-failure.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),error=str(e),automatic_retry=False),indent=2)+'\n');raise
