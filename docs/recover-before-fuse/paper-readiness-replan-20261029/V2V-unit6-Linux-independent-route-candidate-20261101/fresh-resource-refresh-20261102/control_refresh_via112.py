"""Mac operations/opaque transport only; all source controls, SDK dispatch SHA on112."""
from pathlib import Path
import argparse,base64,json,subprocess,shlex
R=Path(__file__).absolute().parent
ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['prepare','dispatch','collect'],required=True);a=ap.parse_args()
payload={'stage':a.stage,'files':{n:base64.b64encode((R/n).read_bytes()).decode() for n in ['authorization.json','refresh_unit6_probe_once.py']}}
if a.stage!='prepare':
 from clearml.backend_api.session import Session
 s=Session();payload['token']=s.add_auth_headers({})['Authorization'].split(' ',1)[1]
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime,uuid,importlib.util,copy
p=json.load(sys.stdin);assert p['stage'] in ['prepare','dispatch','collect']
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');B=Path('/Volumes/Data/test/recover-before-fuse')
relative=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101/fresh-resource-refresh-20261102')
R=root/'namespace'/relative;R.mkdir(exist_ok=True);sources=[]
for n,encoded in p['files'].items():
 assert n in ['authorization.json','refresh_unit6_probe_once.py'];b=base64.b64decode(encoded,validate=True)
 if n.endswith('.py'):compile(b,n,'exec')
 f=R/n
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
 sources.append(dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
if p['stage']=='prepare':
 spec=importlib.util.spec_from_file_location('probe_refresh_source_control',R/'refresh_unit6_probe_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 g=m.source_bindings();controls=[]
 for key,value in [('approved',False),('maximum_new_probe_attempts',2),('probe_source_SHA256','0'*64),('original_collector_SHA256','0'*64),('previous_probe_task','0'*32),('API','http://other'),('FILES','http://other'),('freshness_seconds',901),('original_thresholds_preserved',False),('old_attempt_records_preserved',False),('automatic_retry',True),('model_or_event_recomputation_in_this_probe',True),('no_new_production_attempt_granted_by_this_supplement',False)]:
  bad=copy.deepcopy(g);bad[key]=value
  try:m.validate(bad)
  except AssertionError:controls.append(key)
  else:raise AssertionError('Invalid authority accepted: '+key)
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),sources=sources,original_source_bindings_passed=True,negative_authority_controls=controls,actual_probe_started=False,numeric_or_model_executed=False,Mac_computation=False)
 f=R/'software-controls-on112.json'
 with f.open('x') as out:json.dump(result,out,indent=2)
 print(json.dumps(result));raise SystemExit(0)
assert (R/'software-controls-on112.json').exists()
control=root/'fresh-probe-SDK-control-20261102';control.mkdir(exist_ok=True)
for name in ['cache','tmp']:(control/name).mkdir(exist_ok=True)
if p['stage']=='dispatch':
 with (control/'dispatch-request-once.json').open('x') as out:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),automatic_retry=False),out)
bootstrap=r"""
import os,sys,json,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
sys.path.insert(0,p['source']);sys.argv=[p['source']+'/refresh_unit6_probe_once.py','--stage',p['stage']];runpy.run_path(sys.argv[0],run_name='__main__')
"""
identifier=uuid.uuid4().hex[:12];name='rbf-unit6-fresh-probe-'+p['stage']+'-'+identifier
cmd=['docker','run','-i','--name',name,'--read-only','--gpus','all','--mount',f'type=bind,src={root/"namespace"},dst={B}','--mount',f'type=bind,src={control},dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',bootstrap]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],source=str(B/relative),stage=p['stage'])).encode(),capture_output=True)
(control/(p['stage']+'-'+identifier+'.stdout.log')).write_bytes(r.stdout);(control/(p['stage']+'-'+identifier+'.stderr.log')).write_bytes(r.stderr)
files=[]
for n in ['probe-execution-once.json','readonly-four-card-resource-probe-submission.json','readonly-four-card-resource-full-readback.json','readonly-four-card-resource-collection-observed.json','supplemental-probe-terminal.json']:
 f=R/n
 if f.exists():
  b=f.read_bytes();files.append(dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),stage=p['stage'],exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),files=files,sources=sources,credentials_saved=False,Mac_computation=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
if a.stage=='prepare':
 with (R/'software-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
 print(r.stdout)
else:
 out=R/(a.stage+'-readback');out.mkdir(exist_ok=True)
 for row in result['files']:
  assert Path(row['name']).name==row['name']
  b=base64.b64decode(row['data'],validate=True);f=out/row['name']
  if f.exists():assert f.read_bytes()==b
  else:f.write_bytes(b)
  row['data']=base64.b64encode(f.read_bytes()).decode()
 verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
 v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(dict(files=result['files'])),capture_output=True,text=True,timeout=60);assert v.returncode==0,v.stderr
 (out/'saved-SHA-readback.json').write_text(v.stdout+'\n')
 summary={k:v for k,v in result.items() if k!='files'}
 (out/'SDK-execution-result.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary));assert result['exit']==0
