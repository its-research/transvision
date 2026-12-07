"""Transport four frozen source modules; validate original29 gates on112."""
from pathlib import Path
from clearml.backend_api.session import Session
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
REMOTE=r'''
import sys,json,base64,hashlib,subprocess,datetime
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-original-namespace-materialization-repair-20261102');job=root/'job';pins=json.loads((job/'source-pins.json').read_bytes());ns=root/'original29-namespace';ns.mkdir(exist_ok=False);control=root/'original29-control';control.mkdir();(control/'tmp').mkdir();(control/'cache').mkdir()
for n,data in p['files'].items():
 b=base64.b64decode(data);assert hashlib.sha256(b).hexdigest()==pins[n];q=job/n
 if q.exists():assert q.read_bytes()==b
 else:q.write_bytes(b)
bootstrap=root/'split-bootstrap-original-namespace-repair-20261102.py';assert hashlib.sha256(bootstrap.read_bytes()).hexdigest()==p['bootstrap_SHA256']
env={'__name__':'source_metadata_only','__file__':str(bootstrap)};exec(compile(bootstrap.read_bytes(),str(bootstrap),'exec'),env)
sys.path.insert(0,str(job));materialization=env['materialize_original_namespace'](job,ns)
assert materialization['materialized_original_files']==30 and materialization['materialized_original_bytes']==274696
source_rows=[]
for q in sorted(ns.rglob('*')):
 if q.is_file():source_rows.append(dict(path=str(q.relative_to(ns)),bytes=q.stat().st_size,sha256=hashlib.sha256(q.read_bytes()).hexdigest()))
assert len(source_rows)==30
code="""
import os,sys,json
from pathlib import Path
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
sys.path.insert(0,'/job');from original_semantic_admission_candidate import original_software_gates
result=original_software_gates(Path('/job'),Path('/Volumes/Data/test/recover-before-fuse'))
assert result['original_statement_count']==29 and result['omitted_statement_count']==0 and result['all_original_software_gate_assertions_passed'] is True and result['fresh_cloud_gate_verified'] is True and result['real_database_semantic_audits']==0
Path('/control/original29-software-gates.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
"""
cmd=['docker','run','-i','--read-only','--gpus','all','--mount','type=bind,src='+str(ns)+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(job)+',dst=/job,readonly','--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'])).encode(),capture_output=True)
v=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),source_rows=source_rows,materialization=materialization,Mac_computation=False,no_model_or_event_recomputation=True,numerical_retry_attempt_used=False)
for row in source_rows:assert hashlib.sha256((ns/row['path']).read_bytes()).hexdigest()==row['sha256']
v['materialized30_SHA_unchanged_after_check']=True
report=control/'original29-software-gates.json'
if report.exists():
 b=report.read_bytes();v['report']=dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
(root/'original29-chain-execution.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''
proof=json.loads((H/'preparation-on112.json').read_text());sha=proof['files'][0]['sha256']
names=['original_semantic_admission_candidate.py','verify_semantic_gate_runtime_binding_candidate.py','load_frozen_semantic_oracles_candidate.py','rank_durable_eta_observer_candidate.py']
p=dict(bootstrap_SHA256=sha,files={n:base64.b64encode((C/'job'/n).read_bytes()).decode() for n in names},token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
(H/'original29-transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
if 'report' in v:
 with (H/'original29-software-gates.json').open('xb') as f:f.write(base64.b64decode(v['report']['data']))
 v['report']={k:x for k,x in v['report'].items() if k!='data'}
(H/'original29-chain-execution.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps({k:x for k,x in v.items() if k not in ['source_rows','materialization']}))
if v['exit']!=0:raise SystemExit(v['exit'])
