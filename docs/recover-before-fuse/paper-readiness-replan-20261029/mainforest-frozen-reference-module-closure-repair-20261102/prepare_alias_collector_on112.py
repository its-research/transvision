"""Prepare Linux-only independent collector with original capacity guard intact."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
CODE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast
p=json.load(sys.stdin);raw=base64.b64decode(p['source'],validate=True);assert hashlib.sha256(raw).hexdigest()=='4ec881f875f3a312cf5edc98338637278f0fd6356f18e2708f1efd18654cfaf9';old=raw.decode();s=old;changes=[]
def rep(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b,1);changes.append(a[:75])
rep("I=Path(__file__).resolve().parent.parent;C=Path(__file__).resolve().parent;HOST=", "C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026');I=C.parent;H=Path(__file__).absolute().parent;HOST=")
rep(' import sys\n', " import sys,platform\n assert platform.system()=='Linux','Collector SHA/archive/acceptance work must not run on Mac'\n")
rep('sys.path.insert(0,str(I));sys.path.insert(0,str(C))','sys.path.insert(0,str(I));sys.path.insert(0,str(C));sys.path.insert(0,str(H))')
rep("sha(C/'verify_split_disjoint_four_full46_scope_20261102.py')=='fd2cf94178aa2f109d80e666861f38c805b889d59a8cfb21f2510591880826aa'", "sha(H/'verify_reference_alias_collected_full46.py')=='5cd0b54b8e834ef31a6b5da88cb35b1ada8ba5bf17b8d6c9f34c8236747f0234'")
rep("subpath=C/'authorized-full46-original-namespace-retry-20261102.json'", "subpath=H/'authorized-full46-reference-alias-retry-20261102.json'")
rep("out=C/('terminal-readback-'+task.id)", "out=H/('terminal-readback-'+task.id)")
rep("'attempt-preservation-error') else '.bin'", "'attempt-preservation-error','cuda-module-preflight','original-gates-materialization') else '.bin'")
rep("'attempt-preservation-readback'};assert required<=set(byname) and meta is not None", "'attempt-preservation-readback','cuda-module-preflight'};assert required<=set(byname) and meta is not None\n assert json.loads(Path(byname['cuda-module-preflight']['path']).read_bytes())==result['module_import_preflight']")
rep("routing_source=C/'split-bootstrap-original-namespace-repair-20261102.py';assert sha(routing_source)=='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'", "routing_source=H/'bootstrap_reference_alias_dependency_first.py';assert sha(routing_source)=='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'")
rep("jobpub.artifacts['paired-runtime-job'].hash=='a50686900955d7ebf3a202c830257a96b8d4b7639692e4295d1b09d682da0b14' and jobpub.artifacts['paired-runtime-job'].size==1791255", "jobpub.artifacts['paired-runtime-job'].hash=='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f' and jobpub.artifacts['paired-runtime-job'].size==1791462")
rep('from verify_split_disjoint_four_full46_scope_20261102 import verify_collected','from verify_reference_alias_collected_full46 import verify_collected')
rep("job=C/'job'", "job=H/'job'")
rep("job_archive=job.parent/'paired-runtime-job.tar.gz'", "job_archive=H/'paired-runtime-job-reference-alias-repair.tar.gz'")
compile(s,'collect_reference_alias_outputs.py','exec')
oldfunc={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(old).body if isinstance(n,ast.FunctionDef)};newfunc={n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
assert [n for n in oldfunc if oldfunc[n]!=newfunc[n]]==['main']
checks=['all original SHA, download and save function AST unchanged','Linux-only execution guard','additional registered preflight report required and equals bootstrap proof','new exact package/bootstrap/independent verifier pins']
for needle in ['assert shutil.disk_usage(out).free>expected+5*1024**3',"assert not part.exists()",'n==artifact.size and h.hexdigest()==artifact.hash',"all_registered_artifacts_SHA_verified=True",'from verify_registered_attempt_archive import verify_archive',"sequences=46,events=7445,factor_rows=225177",'full_goal_A_K_accepted=False']:
 assert needle in s;checks.append('retained '+needle)
root=Path('/home/lbin/rbf-mainforest-reference-alias-collector-preparation-20261102');root.mkdir(exist_ok=False);(root/'collect_reference_alias_outputs.py').write_text(s)
report=dict(checks=checks,count=len(checks),source_bytes=len(s.encode()),source_SHA256=hashlib.sha256(s.encode()).hexdigest(),original_collector_SHA256=hashlib.sha256(raw).hexdigest(),original_capacity_and_full_artifact_SHA_guards_unchanged=True,actual_terminal_collection_performed=False,full46_numeric_acceptance=False,remaining_runtime_requirement='Linux SDK/namespace/job and source freezes mounted; sufficient complete artifact storage or separately reviewed stream-preserving collection route')
(root/'software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(report=report,source=base64.b64encode(s.encode()).decode())))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(dict(source=base64.b64encode((C/'collect_original_namespace_repair_outputs_20261102.py').read_bytes()).decode())),text=True,capture_output=True,timeout=30)
(H/'collector-preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout);(H/'collect_reference_alias_outputs.py').write_bytes(base64.b64decode(v['source'],validate=True));(H/'collector-software-controls-on112.json').write_text(json.dumps(v['report'],indent=2)+'\n');print(json.dumps(v['report']))
