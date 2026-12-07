"""Source metadata transport only on Mac; original gate statements run on112."""
from pathlib import Path
from clearml.backend_api.session import Session
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
C=B/'forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026'
D='source-freezes/rbf-independent-action-capacity-undecided-v2-20261002'
DISCOVER=r'''
from pathlib import Path
import sys,json,base64,hashlib
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-original-gate-materialization-repair-20261102');job=root/'job';pins=json.loads((job/'source-pins.json').read_bytes())
raw=base64.b64decode(p['union']);assert hashlib.sha256(raw).hexdigest()==pins['full-original-namespace-union-manifest-20261024.json'];union=json.loads(raw);rows={r['bundle_relative_path']:r for r in union['files']};assert len(rows)==32696
freeze=base64.b64decode(p['freeze']);D='source-freezes/rbf-independent-action-capacity-undecided-v2-20261002';f=json.loads(freeze);assert hashlib.sha256(freeze).hexdigest()==rows[D+'/source-freeze.json']['sha256']
needed={D+'/source-freeze.json',D+'/source-control.json','source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004/accept_final_refit_cohort.py'}
folders={'gate':'source-freezes/rbf-independent-exclusive-forest-structure-recovery-v1-20261002','action_gate':'source-freezes/rbf-independent-legal-action-search-v1-20261002','feature_gate':'source-freezes/rbf-independent-runtime-cache203-context-v1-20261002','capacity_gate':D}
manifest=json.loads((job/'gates/manifest.json').read_bytes())
for r in manifest['files']:
 g=json.loads((job/'gates'/r['bundle_relative_path']).read_bytes())
 if r['role'] not in folders:continue
 for n,h in g['sources'].items():
  rel=folders[r['role']]+'/'+n;assert rows[rel]['sha256']==h;needed.add(rel)
for n,h in f['sources'].items():
 rel=D+'/'+n;assert rows[rel]['sha256']==h;needed.add(rel)
needed.add('source-freezes/rbf-independent-legal-action-search-v1-20261002/decoder.py')
result=dict(original_union_SHA=hashlib.sha256(raw).hexdigest(),rows=[rows[n] for n in sorted(needed)],original_union_gate_receipts_missing=[r['bundle_relative_path'] for r in manifest['files'] if r['bundle_relative_path'] not in rows],original_job_gate_receipts_retained=True)
(root/'software-gate-dependency-discovery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
'''
def ssh(code,payload):
 return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True)
r=ssh(DISCOVER,dict(union=base64.b64encode((C/'job/full-original-namespace-union-manifest-20261024.json').read_bytes()).decode(),freeze=base64.b64encode((B/D/'source-freeze.json').read_bytes()).decode()))
(H/'gate-chain-discovery-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
discovery=json.loads(r.stdout);(H/'gate-chain-dependencies-on112.json').write_text(r.stdout+'\n')
names=['original_semantic_admission_candidate.py','verify_semantic_gate_runtime_binding_candidate.py','load_frozen_semantic_oracles_candidate.py','rank_durable_eta_observer_candidate.py']
payload=dict(files=[dict(row,data=base64.b64encode((B/row['bundle_relative_path']).read_bytes()).decode()) for row in discovery['rows']],job_files={n:base64.b64encode((C/'job'/n).read_bytes()).decode() for n in names},token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1])
RUN=r'''
from pathlib import Path
import json,sys,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-original-gate-materialization-repair-20261102');job=root/'job';ns=root/'original-gate-chain-namespace';ns.mkdir(exist_ok=False);control=root/'gate-chain-control';control.mkdir();(control/'tmp').mkdir();(control/'cache').mkdir()
pins=json.loads((job/'source-pins.json').read_bytes());proof=[]
for row in p['files']:
 rel=Path(row['bundle_relative_path']);assert not rel.is_absolute() and '..' not in rel.parts
 b=base64.b64decode(row['data']);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256'];q=ns/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b);assert hashlib.sha256(q.read_bytes()).hexdigest()==row['sha256'];proof.append(dict(path=str(rel),sha256=row['sha256']))
for n,data in p['job_files'].items():
 b=base64.b64decode(data);assert hashlib.sha256(b).hexdigest()==pins[n];(job/n).write_bytes(b)
bootstrap=root/'split-bootstrap-original-gates-repair-20261102.py';assert hashlib.sha256(bootstrap.read_bytes()).hexdigest()=='b398421c7496f467da1b93b432572f0f2d719f21956df21e87b3ceda9257612a'
env={'__name__':'source_metadata_only','__file__':str(bootstrap)};exec(compile(bootstrap.read_bytes(),str(bootstrap),'exec'),env)
materialization=env['materialize_original_gate_receipts'](job,ns)
code="""
import os,sys,json,hashlib
from pathlib import Path
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
sys.path.insert(0,'/job');from original_semantic_admission_candidate import original_software_gates
result=original_software_gates(Path('/job'),Path('/Volumes/Data/test/recover-before-fuse'))
assert result['original_statement_count']==29 and result['omitted_statement_count']==0 and result['all_original_software_gate_assertions_passed'] is True and result['fresh_cloud_gate_verified'] is True and result['real_database_semantic_audits']==0
Path('/control/original29-software-gates.json').write_text(json.dumps(result,indent=2)+'\\n');print(json.dumps(result))
"""
cmd=['docker','run','-i','--read-only','--gpus','all','--mount','type=bind,src='+str(ns)+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(job)+',dst=/job,readonly','--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'])).encode(),capture_output=True)
v=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),metadata_sources=proof,materialization=materialization,no_model_or_event_numeric_execution=True,Mac_computation=False,experiment_retry_attempt_used=False)
for row in proof:assert hashlib.sha256((ns/row['path']).read_bytes()).hexdigest()==row['sha256']
v['source_metadata_SHA_unchanged_after_check']=True
(root/'original29-chain-execution.json').write_text(json.dumps(v,indent=2)+'\n')
report=control/'original29-software-gates.json'
if report.exists():
 b=report.read_bytes();v['report']=dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
print(json.dumps(v))
'''
r=ssh(RUN,payload);(H/'original29-chain-transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
if 'report' in v:
 with (H/'original29-software-gates.json').open('xb') as f:f.write(base64.b64decode(v['report']['data']))
 v['report']={k:x for k,x in v['report'].items() if k!='data'}
(H/'original29-chain-execution.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
if v['exit']!=0:raise SystemExit(v['exit'])
