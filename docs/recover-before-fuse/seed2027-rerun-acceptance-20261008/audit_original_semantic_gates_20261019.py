"""Evaluate original local software gate assertions, without replay or transport."""
import ast,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
P=Path(__file__).resolve().parent
ROOT=Path('/Volumes/Data/test/recover-before-fuse')
D=ROOT/'source-freezes/rbf-independent-action-capacity-undecided-v2-20261002'
STRUCTURE_D=ROOT/'source-freezes/rbf-independent-exclusive-forest-structure-recovery-v1-20261002'
ACTION_D=ROOT/'source-freezes/rbf-independent-legal-action-search-v1-20261002'
CACHE_D=ROOT/'source-freezes/rbf-independent-runtime-cache203-context-v1-20261002'
DRIVER=ROOT/'source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004/accept_final_refit_cohort.py'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(DRIVER)=='06fc3b18417c54169a327e69e2b6d5fafdd800445696d786c0d67b152adb0b2f'
tree=ast.parse(DRIVER.read_text());main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main')
# Select the frozen local preflight statements verbatim. Network assertions are
# explicitly retained as pending, never converted into passing local evidence.
nodes=[];active=False;omitted=[]
for node in main.body:
 text=ast.unparse(node)
 if text.startswith('gate ='):active=True
 if text.startswith('final_driver_binding ='):break
 if not active:continue
 if 'gate_task' in text:
  omitted.append(text);continue
 nodes.append(node)
assert len(omitted)==3,omitted
namespace=dict(Path=Path,json=json,sha=sha,ROOT=ROOT,D=D,STRUCTURE_D=STRUCTURE_D,ACTION_D=ACTION_D,CACHE_D=CACHE_D)
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(DRIVER),'exec'),namespace)
proofs=[]
for key in ['gate','action_gate','own_gate','feature_gate','capacity_gate']:
 f=namespace[key];proofs.append({'role':key,'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)})
manifest=json.loads((P/'semantic-input-bundle-manifest-20261019.json').read_bytes());included={x['original_path'] for x in manifest['files']}
record={'checked_at':datetime.now(timezone.utc).isoformat(),'original_driver_sha256':sha(DRIVER),'original_local_assertions_passed':True,'evaluated_statement_count':len(nodes),'gate_files':proofs,'cloud_gate_pending_statements':omitted,'own_state_task_id':namespace['og']['task_id'],'registered_artifacts_expected':namespace['og']['registered_artifacts'],'gate_files_absent_from_raw_cache_bundle':[x['path'] for x in proofs if x['path'] not in included],'raw_cache_manifest_modified':False,'remote_transfer_performed':False,'real_semantic_database_audits':0,'scientific_acceptance':False}
with (P/'semantic-original-gates-local-audit-20261019.json').open('x') as f:json.dump(record,f,indent=2)
print(json.dumps(record,indent=2))
if __name__=='__main__':pass
