"""Read-only source routing audit. Mac transports text;112 validates identities."""
from pathlib import Path
import json,subprocess,shlex
P=Path(__file__).absolute().parent.parent
code=r'''
from pathlib import Path
import sys,json,hashlib,datetime
p=json.load(sys.stdin);assert hashlib.sha256(p['entry'].encode()).hexdigest()=='c4323a55dca5014d636dfefd84d941c4d9755168818eec22a900c20f45e3bc85'
B=Path('/Volumes/Data/test/recover-before-fuse');logical=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher-idle-wait-full0087-control-20261030/compare_once.py'
ns={'__name__':'source_routing_only','__file__':str(logical)};exec(compile(p['entry'],'original_metadata_definitions.py','exec'),ns)
root=Path('/home/lbin/rbf-teacher3407-final-sixscope-namespace-20261101');raw=(root/'source-inventory.json').read_bytes();assert hashlib.sha256(raw).hexdigest()=='891f8ce5427f87f60f43ae507bbbc1a4ff194fff0d66e224e41737da3c33bb5b'
index=json.loads(raw);found=[];missing=[];platform_files=[]
for path,pin in ns['PINS'].items():
 if '.dylib' in str(path):platform_files.append({'canonical':str(path),'original_Mac_SHA':pin,'Linux_counterpart_not_yet_qualified_for_this_control':True});continue
 q=root/'namespace'/path.relative_to(B)
 if q.is_file():
  h=hashlib.sha256(q.read_bytes()).hexdigest();assert h==pin;found.append({'canonical':str(path),'existing112':str(q),'bytes':q.stat().st_size,'SHA256':h})
 else:
  matches=[str(root/'namespace'/r) for r,s in index.items() if s['sha256']==pin]
  for m in matches:assert hashlib.sha256(Path(m).read_bytes()).hexdigest()==pin
  missing.append({'canonical':str(path),'expected_SHA256':pin,'existing_other_path_SHA_matches':matches})
print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'original_entry_SHA256':hashlib.sha256(p['entry'].encode()).hexdigest(),'existing_verified_sources':found,'missing_canonical_sources':missing,'original_Mac_BLAS_sources_not_masqueraded_as_Linux':platform_files,'requires_explicit_Linux_runtime_binding_and_unchanged_numeric_function_AST':True,'entry_run_or_numeric_or_model':False,'source_files_transferred':False,'paired_execution_slot_consumed':False,'full0087_original20events_17307labels_two_phases_required':True}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({'entry':(P/'teacher-idle-wait-full0087-control-20261030/compare_once.py').read_text()}),text=True,capture_output=True,timeout=60)
if r.returncode:raise SystemExit(r.stderr)
out=P/'blanket-approved-remote-dispatch-20261101/idle0087-existing112-source-routing-20261102.json'
with out.open('x') as f:f.write(r.stdout)
x=json.loads(r.stdout);print(json.dumps({'existing_verified_sources':len(x['existing_verified_sources']),'missing_canonical_sources':x['missing_canonical_sources'],'Linux_BLAS_contract_still_needed':True,'actual_numeric_slot_used':False}))
