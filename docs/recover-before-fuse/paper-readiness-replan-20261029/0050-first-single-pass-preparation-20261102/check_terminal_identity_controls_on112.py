"""Synthetic CID/start/manifest safety controls run on112, not on Mac."""
from pathlib import Path
import json,subprocess,shlex
H=Path(__file__).absolute().parent
code=r'''
import sys,json,hashlib,copy,datetime
p=json.load(sys.stdin);h=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert h(p['controller'])=='9970226aa34a7d00440047b5ec1b08ebd47915aa263d5cc5e12b83e8c079cbe2'
assert h(p['inventory'])=='8236ede3c190993b889d7fac1601e580494550608add066a2e411ae3ca842b30'
a={'__name__':'identity_only','__file__':'/tmp/P/series/sequence0050/controller.py'};exec(compile(p['controller'],'controller.py','exec'),a)
b={'__name__':'identity_only'};exec(compile(p['inventory'],'inventory.py','exec'),b)
name='rbf-original1337-first0050-cache-numeric-20261031-numeric';cid='a'*64;start='2026-11-02T00:00:00.123456Z'
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
launch={'actual_docker_launch_exit_code':0,'automatic_retry':False,'container_name':name,'container_ID':cid,'command':['/job/run_first0050_complete_cache_candidate.py','9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4']}
r={'mode':'numeric','actual_SSH_exit_code':0,'automatic_retry':False,'stdout':json.dumps(launch)}
o={'Id':cid,'Image':image,'Name':'/'+name,'Args':['/job/run_first0050_complete_cache_candidate.py'],'State':{'StartedAt':start,'Status':'exited','Running':False,'ExitCode':0,'OOMKilled':False,'Dead':False,'Restarting':False,'FinishedAt':'2026-11-02T00:01:00Z'}}
a['validated_launch'](r,o);b['validate_completed_identity'](o,cid,start)
reject=0
for key,value in [('Id','b'*64),('Image','wrong'),('Name','/wrong'),('Args',['/job/wrong.py'])]:
 x=copy.deepcopy(o);x[key]=value
 try:b['validate_completed_identity'](x,cid,start)
 except (AssertionError,KeyError):reject+=1
 else:raise AssertionError('accepted identity tamper '+key)
for key,value in [('StartedAt','2026-11-02T00:00:01Z'),('Status','running'),('Running',True),('ExitCode',1),('OOMKilled',True),('Dead',True),('Restarting',True),('FinishedAt','0001-01-01T00:00:00Z')]:
 x=copy.deepcopy(o);x['State'][key]=value
 try:b['validate_completed_identity'](x,cid,start)
 except (AssertionError,KeyError):reject+=1
 else:raise AssertionError('accepted state tamper '+key)
for key,value in [('mode','preflight'),('actual_SSH_exit_code',1),('automatic_retry',True)]:
 x=copy.deepcopy(r);x[key]=value
 try:a['validated_launch'](x,o)
 except AssertionError:reject+=1
 else:raise AssertionError('accepted receipt tamper '+key)
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'candidate_controller_SHA256':h(p['controller']),'candidate_inventory_SHA256':h(p['inventory']),'positive_synthetic_launch_and_terminal_identity':True,'negative_identity_and_receipt_rejections':reject,'actual_container_inspection_or_collection_executed':False,'numeric_or_model_executed':False,'Mac_controls_or_SHA':False}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({'controller':(H/'collect0050_outputs_via112_once.py').read_text(),'inventory':(H/'collect0050_terminal_inventory_remote.py').read_text()}),text=True,capture_output=True,timeout=60)
with (H/'terminal-identity-controls-execution.json').open('x') as f:json.dump({'exit_code':r.returncode,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
with (H/'terminal-identity-controls-on112.json').open('x') as f:f.write(r.stdout)
print(r.stdout)
