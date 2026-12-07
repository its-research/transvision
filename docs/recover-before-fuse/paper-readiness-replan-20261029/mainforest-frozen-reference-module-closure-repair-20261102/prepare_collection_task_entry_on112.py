"""Assemble and exercise source-only independent collection entry on112."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
I=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation')
paths={
 'local/collect_reference_alias_outputs.py':H/'collect_reference_alias_outputs.py',
 'local/verify_reference_alias_collected_full46.py':H/'verify_reference_alias_collected_full46.py',
 'local/bootstrap_reference_alias_dependency_first.py':H/'bootstrap_reference_alias_dependency_first.py',
 'original/verify_registered_attempt_archive.py':I/'verify_registered_attempt_archive.py',
 'original/verify_collected_full46_scope.py':I/'verify_collected_full46_scope.py',
 'original/authorized-two-package-publication.json':I/'authorized-two-package-publication.json'}
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,importlib.util,tempfile,copy
p=json.load(sys.stdin);template=base64.b64decode(p['template'],validate=True).decode();embedded={}
pins={'local/collect_reference_alias_outputs.py':'a1995175711a516ee6199950b24b72216a3be7f1978c1d9b23afd35e430847d6','local/verify_reference_alias_collected_full46.py':'5cd0b54b8e834ef31a6b5da88cb35b1ada8ba5bf17b8d6c9f34c8236747f0234','local/bootstrap_reference_alias_dependency_first.py':'545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768','original/verify_registered_attempt_archive.py':'e95fb32715801ecc0acea749b40abc461cc7e53d23491ff009d8033a8539e7fd','original/verify_collected_full46_scope.py':'e62d6aa0e6ebba16cd2473678518e3c4ab0382535b886af83f5d2e0feeb85aaf'}
assert set(p['files'])==set(pins)|{'original/authorized-two-package-publication.json'}
for name,encoded in p['files'].items():
 raw=base64.b64decode(encoded,validate=True);digest=hashlib.sha256(raw).hexdigest()
 if name in pins:assert digest==pins[name]
 else:
  publication=json.loads(raw);assert publication['task_id']=='11dd8b2e6c9848ed8f7b883fd623590f' and publication['status']=='completed' and publication['all_two_packages_full_SHA_readback_passed'] is True
  assert len(publication['files'])==2 and all(r['full_byte_SHA_readback_passed'] is True for r in publication['files'])
 embedded[name]=dict(base64=encoded,bytes=len(raw),sha256=digest)
marker='EMBEDDED = None  # Filled and fully SHA checked by the112 source assembler.';assert template.count(marker)==1
source=template.replace(marker,'EMBEDDED = '+repr(embedded));compile(source,'collection_task_entry.py','exec')
root=Path('/home/lbin/rbf-mainforest-reference-alias-collection-task-preparation-v2-20261102');root.mkdir(exist_ok=False);path=root/'collection_task_entry.py';path.write_text(source)
spec=importlib.util.spec_from_file_location('collection_task_control',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=['five exact existing code SHA pins verified','original completed two-package publication identity and both readbacks verified','actual Linux source-only entry module imports without SDK or model execution']
g=dict(approved=True,scope='mainforest2027_reference_alias_independent_terminal_collection_once',maximum_attempts=1,automatic_retry=False,bootstrap_sha256=m.BOOTSTRAP,job_sha256=m.JOB_SHA,source_task='a'*32,sequences=46,events=7445,factor_rows=225177,semantic_tolerance=[1e-8,1e-8],factor_tolerance=[1e-4,1e-4],preserve_existing_tasks=True,source_deletion_allowed=False,Mac_computation_allowed=False)
assert m.validate_collection_plan(g)=='a'*32;checks.append('matching synthetic scope accepted; not actual collection authorization')
for key,val in [('approved',False),('scope','other'),('maximum_attempts',True),('maximum_attempts',2),('automatic_retry',True),('bootstrap_sha256','0'*64),('job_sha256','0'*64),('source_task','6291e52825e245a08c9a113fd80d1707'),('source_task','../bad'),('sequences',45),('events',7444),('factor_rows',225176),('semantic_tolerance',[1e-7,1e-7]),('factor_tolerance',[1e-3,1e-3]),('preserve_existing_tasks',False),('source_deletion_allowed',True),('Mac_computation_allowed',True)]:
 bad=dict(g);bad[key]=val
 try:m.validate_collection_plan(bad)
 except AssertionError:checks.append('reject scope '+key+':'+str(val))
 else:raise AssertionError('invalid collection scope accepted')
with tempfile.TemporaryDirectory(prefix='rbf-collection-stage-fixture-') as directory:
 directory=Path(directory);m.C=directory/'namespace'/'support'/'C';local=directory/'local';a=m.stage_sources(local,False);b=m.stage_sources(local,True)
 assert len(a)==len(b)==3
 assert len(m.stage_sources(local,False))==3 and len(m.stage_sources(local,True))==3;checks.append('all six real embedded files staged and same bytes rechecked in isolated fixture')
 target=local/'collect_reference_alias_outputs.py';target.write_text('tamper')
 try:m.stage_sources(local,False)
 except AssertionError:checks.append('conflicting existing source rejected without overwrite')
 else:raise AssertionError('source conflict accepted')
 assert target.read_text()=='tamper'
with tempfile.TemporaryDirectory(prefix='rbf-collection-symlink-fixture-') as directory:
 directory=Path(directory);local=directory/'local';local.symlink_to(directory,target_is_directory=True)
 try:m.stage_sources(local,False)
 except AssertionError:checks.append('symlink destination rejected')
 else:raise AssertionError('symlink accepted')
for needle in ["assert platform.system()=='Linux'", "assert str(source.status) in ('completed','failed','stopped')", 'route.admit(task,plan,workspace)',"assert not BASE.exists()",'total+route.ASSETS',"+selected_bytes+5*1024**3",'checker.validate_published_job(job,jobtar)',"[sys.executable,'-B',str(local/'collect_reference_alias_outputs.py')]",'source.reload();assert',"accepted['full_goal_A_K_accepted'] is False",'retries=0,delete_after_upload=False']:
 assert needle in source;checks.append('retained boundary '+needle)
assert 'Task.enqueue' not in source and 'Task.clone' not in source and '.mark_stopped' not in source;checks.append('entry cannot submit/restart/stop experiments')
report=dict(checks=checks,count=len(checks),embedded_files={n:{k:v for k,v in r.items() if k!='base64'} for n,r in embedded.items()},source_bytes=len(source.encode()),source_SHA256=hashlib.sha256(source.encode()).hexdigest(),actual_Task_created=False,actual_HTTP_transfers=0,actual_runtime_resource_admission=False,actual_collection=False,full46_accepted=False,source_only_preparation=True)
(root/'software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source=base64.b64encode(source.encode()).decode())))
'''
payload=dict(template=base64.b64encode((H/'collection_task_entry_template.py').read_bytes()).decode(),files={n:base64.b64encode(p.read_bytes()).decode() for n,p in paths.items()})
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
(H/'collection-task-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout);(H/'collection_task_entry.py').write_bytes(base64.b64decode(v['source'],validate=True));(H/'collection-task-software-controls-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
