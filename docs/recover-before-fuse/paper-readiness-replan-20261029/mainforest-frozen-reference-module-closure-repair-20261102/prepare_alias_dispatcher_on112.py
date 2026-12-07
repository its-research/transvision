"""Prepare a held one-shot dispatcher; no API submission in this builder."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True);old=raw.decode();s=old;checks=[]
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b,1);checks.append('strict single replacement '+a[:70])
replace("I=C.parent;REC=C/'authorized-full46-original-namespace-retry-20261102.json'", "I=C.parent;H=Path(__file__).absolute().parent;REC=H/'authorized-full46-reference-alias-retry-20261102.json'")
replace("'mainforest2027_original_namespace_materialization_full46_retry_once'", "'mainforest2027_reference_alias_dependency_first_full46_retry_once'")
replace("grant['previous_failed_task']=='fb8dc175d0cb45f3bc8903a9cd6efebc'", "grant['previous_failed_task']=='6291e52825e245a08c9a113fd80d1707'")
replace("grant['bootstrap_SHA256']=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'", "grant['bootstrap_SHA256']=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'")
replace("assert grant['source_packages_unchanged'] is True", "assert grant['original_namespace_unchanged'] is True and grant['job_package_SHA256']=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f' and grant['semantic_tolerance']==[1e-8,1e-8] and grant['factor_tolerance']==[1e-4,1e-4]")
replace("assert grant['reuse6_fresh40'] is True and grant['preserve_live_tasks'] is True", "assert grant['reuse6_fresh40'] is True and grant['preserve_live_tasks'] is True\nassert grant['terminal_collection_approved'] is True and grant['collection_entry_SHA256']=='c4527852983c7481dd5ac596f1799777b75870df69eeeb7d507441d2fedab20c'\nassert type(grant['collection_maximum_attempts']) is int and grant['collection_maximum_attempts']==1\nassert grant['source_code_API']=='http://10.100.35.118:8008' and grant['artifact_files_host']=='http://10.100.34.118:8081'\nassert Session.get_api_server_host().rstrip('/')=='http://10.100.35.118:8008'")
replace("previous.data.script.diff==(C/'split-bootstrap-disjoint-four-20261102.py').read_text()", "previous.data.script.diff==(C/'split-bootstrap-original-namespace-repair-20261102.py').read_text()")
oldgate="assert sha(Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-fb8dc175-failed-terminal-readback-20261102/collection-state.json'))=='2a13c4f169ab151b1e1abd54f6df771d39278303ff8f5e93ec703d31f2476989'"
newgate="""archive_root=Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-6291e528-full-failure-archive-readback-20261102')
proof_path=archive_root/'full-failure-archive-readback.json'
assert (archive_root/'attempt-preservation.tar').stat().st_size==35727575040
state=json.loads((archive_root/'state.json').read_bytes());assert state['stage']=='complete_source_and_saved_archive_all234_member_SHA_passed' and state['full_archive_SHA_verified'] is True
proof=json.loads(proof_path.read_bytes())
assert proof['source_task']==previous.id and proof['saved_archive_bytes']==35727575040 and proof['saved_archive_sha256']=='15f649531899bb0419e3f2b1a457aeef6becde71d3d2f2baa15e48f381717482'
assert proof['all_member_SHA_verified'] is True and len(proof['members'])==len({r['name'] for r in proof['members']})==234
assert proof['source_HTTP_full_SHA_verified'] is True and proof['registered_index_sha256']=='6e673e34ce6286aefa17fb4d77f31acd3d85663bc4017b819362b4ffa5dd40ec'
assert proof['entry_SHA256']=='1f43b2484d7c3662e99711f8e70d9936de37a5aeb07b7e47b111f64af5b9997e' and proof['archive_payload_saved_on112'] is False and proof['Mac_computation'] is False and proof['scientific_acceptance'] is False
code="from pathlib import Path;import hashlib;print(hashlib.sha256(Path('/home/lbin/rbf-mainforest6291-full-failure-archive-stream-20261102/saved-archive-and-all-members-SHA.json').read_bytes()).hexdigest())"
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
assert sha(proof_path)==r.stdout.strip(),'saved local proof differs from original112 full stream receipt'
a=previous.artifacts['attempt-preservation'];assert a.size==proof['saved_archive_bytes'] and a.hash==proof['saved_archive_sha256']
"""
replace(oldgate,newgate)
replace("with (C/'authorized-full46-dispatch.lock')", "with (H/'authorized-reference-alias-full46-dispatch.lock')")
replace("source=(C/'split-bootstrap-original-namespace-repair-20261102.py').read_text();assert sha(C/'split-bootstrap-original-namespace-repair-20261102.py')=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'", "source=(H/'bootstrap_reference_alias_dependency_first.py').read_text();assert sha(H/'bootstrap_reference_alias_dependency_first.py')=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'")
replace("bootstrap_sha256='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'", "bootstrap_sha256='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'")
replace("jobpub=json.loads((C/'authorized-job-publication.json').read_bytes())", "jobpub=json.loads((H/'authorized-alias-job-publication.json').read_bytes())")
replace("asset.size==1791255 and asset.hash=='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14'", "asset.size==1791462 and asset.hash=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'")
replace("job_unpacked_bytes=16968500,minimum_pre_input_free_bytes_candidate=112335929331", "job_unpacked_bytes=16978236,minimum_pre_input_free_bytes_candidate=112335939274")
replace("C/'split-bootstrap-original-namespace-repair-20261102.py');routing", "H/'bootstrap_reference_alias_dependency_first.py');routing")
replace("authority='Human approved this separate large-mount full46 once retry after live runtime admission; reuse original six sequences, independently recompute remaining40; preserve teacher, original packages and tolerances'", "authority='Requires separate human approval: dependency-first original reference alias repair; full failed6291 archive preservation; same original46/7445/225177 scope, reuse6 fresh40, original tolerances and no task mutation'")
replace("name='forest2027 full46 split-storage reuse6 fresh40 authorized once 20261026'", "name='forest2027 full46 reference alias dependency-first reuse6 fresh40 once 20261102'")
compile(s,'dispatch_reference_alias_full46_once.py','exec')
original={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)};new={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)};assert original==new
for needle in ["routing.validate_worker_ownership", "for queue in (Q4,Q8)", "task.data.to_dict()['container']==parent.data.to_dict()['container']", "assert not REC.exists()", "full_runtime_resource_admitted=False", "Task.enqueue(task,queue_id=Q4)"]:
 assert needle in s;checks.append('retained '+needle)
assert s.index("assert sha(proof_path)")<s.index('Task.clone(') and s.index('routing.validate_worker_ownership')<s.index('Task.clone(');checks.append('failure preservation and live ownership precede task creation')
root=Path('/home/lbin/rbf-mainforest-reference-alias-dispatch-preparation-v3-20261102');root.mkdir(exist_ok=False);(root/'dispatch_reference_alias_full46_once.py').write_text(s)
report=dict(count=len(checks),checks=checks,source_bytes=len(s.encode()),source_SHA256=hashlib.sha256(s.encode()).hexdigest(),original_dispatcher_SHA256=hashlib.sha256(raw).hexdigest(),all_original_API_and_remote_SHA_functions_AST_unchanged=True,Task_created=False,automatic_retry=False,actual_runtime_admission=False,full46_acceptance=False)
(root/'software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(source=base64.b64encode(s.encode()).decode(),report=report)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(source=base64.b64encode((C/'dispatch_original_namespace_repair_once_20261102.py').read_bytes()).decode())),text=True,capture_output=True,timeout=30)
(H/'dispatcher-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout);(H/'dispatch_reference_alias_full46_once.py').write_bytes(base64.b64decode(v['source'],validate=True));(H/'dispatcher-software-controls-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
