"""Mac transports source; source transformation, AST checks and SHA run on112."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,importlib.util,copy
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True);assert hashlib.sha256(raw).hexdigest()=='fd2cf94178aa2f109d80e666861f38c805b889d59a8cfb21f2510591880826aa';old=raw.decode()
oldsha='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14';newsha='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
assert old.count(oldsha)==1 and old.count('+1791255+')==1
helper="""def validate_module_preflight(bootstrap,pins):
 proof=bootstrap['module_import_preflight']
 assert type(proof['exit']) is int and proof['exit']==0
 assert proof['stderr']=='' and proof['numerical_or_model_inputs_supplied'] is False
 names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
 assert proof['source_files']=={n:pins['cuda-fresh/'+n] for n in names}
 assert proof['source_files']['oracle.py']==proof['source_files']['frozen_cpu_reference.py']=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
 observed=json.loads(proof['stdout'])
 assert observed['only_module_import_and_source_checks'] is True
 assert observed['original_CPU_reference_loaded'] is True
 assert observed['GPU_or_model_or_database_math_executed'] is False
 assert observed['full_numeric_acceptance'] is False
 return proof

"""
anchor='pins=validate_published_job(job,job_archive)'
# The assignment shares the function's first statement line.
assert old.count(anchor)==1
s=old.replace(oldsha,newsha,1).replace('+1791255+','+1791462+',1)
where='def verify_collected(*,';assert s.count(where)==1;s=s.replace(where,helper+where,1)
s=s.replace(anchor,anchor+'\n validate_module_preflight(bootstrap,pins)',1)
reversed=s.replace(helper,'',1).replace('\n validate_module_preflight(bootstrap,pins)','',1).replace(newsha,oldsha,1).replace('+1791462+','+1791255+',1)
assert reversed==old
compile(s,'verify_reference_alias_collected_full46.py','exec')
root=Path('/home/lbin/rbf-mainforest-reference-alias-collected-verifier-preparation-20261102');root.mkdir(exist_ok=False)
source=root/'verify_reference_alias_collected_full46.py';source.write_text(s)
spec=importlib.util.spec_from_file_location('alias_collected',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
jobroot=Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102')
package=jobroot/'paired-runtime-job-reference-alias-repair.tar.gz'
if not package.exists():
 # Preparation produced the package outside its extracted job directory.
 candidates=list(jobroot.glob('*.tar.gz'));assert len(candidates)==1;package=candidates[0]
pins=m.validate_published_job(jobroot/'job',package)
assert len(pins)==99
checks=['actual100-member alias package validated with all source pins','full original verifier source byte-reversal passed']
names=['oracle.py','frozen_cpu_reference.py','independent_batched_history.py','full_sequence_GPU_candidate.py','bulk_kernel_candidate.py','qualify_bulk_full_sequence_module_fix.py']
proof=dict(exit=0,stderr='',numerical_or_model_inputs_supplied=False,source_files={n:pins['cuda-fresh/'+n] for n in names},stdout=json.dumps(dict(only_module_import_and_source_checks=True,original_CPU_reference_loaded=True,GPU_or_model_or_database_math_executed=False,full_numeric_acceptance=False)))
m.validate_module_preflight(dict(module_import_preflight=proof),pins);checks.append('valid module preflight accepted; not numeric qualification')
for key,val in [('exit',True),('exit',1),('stderr','warning'),('numerical_or_model_inputs_supplied',True),('source_files',{}),('source_files',dict(proof['source_files'],oracle='0'*64))]:
 bad=copy.deepcopy(proof);bad[key]=val
 try:m.validate_module_preflight(dict(module_import_preflight=bad),pins)
 except AssertionError:checks.append('reject preflight '+key+':'+str(val))
 else:raise AssertionError('bad preflight accepted')
for key,val in [('only_module_import_and_source_checks',False),('original_CPU_reference_loaded',False),('GPU_or_model_or_database_math_executed',True),('full_numeric_acceptance',True)]:
 bad=copy.deepcopy(proof);obs=json.loads(bad['stdout']);obs[key]=val;bad['stdout']=json.dumps(obs)
 try:m.validate_module_preflight(dict(module_import_preflight=bad),pins)
 except AssertionError:checks.append('reject observation '+key)
 else:raise AssertionError('bad observation accepted')
try:m.validate_module_preflight({},pins)
except KeyError:checks.append('missing module preflight rejected')
else:raise AssertionError('missing preflight accepted')
report=dict(checks=checks,count=len(checks),source_bytes=len(s.encode()),source_SHA256=hashlib.sha256(s.encode()).hexdigest(),original_verifier_SHA256=hashlib.sha256(raw).hexdigest(),original_numeric_scope_and_receipt_assertions_unchanged=True,only_package_identity_size_and_additional_module_proof_gate_changed=True,full46_numeric_acceptance=False,Task_created=False)
(root/'software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source=base64.b64encode(s.encode()).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(source=base64.b64encode((C/'verify_split_disjoint_four_full46_scope_20261102.py').read_bytes()).decode())),text=True,capture_output=True,timeout=30)
(H/'collected-verifier-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout);(H/'verify_reference_alias_collected_full46.py').write_bytes(base64.b64decode(v['source'],validate=True));(H/'collected-verifier-software-controls-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
