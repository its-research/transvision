"""Pure authority/provenance controls; never launch or read original databases."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('held_storage_retry',P/'dispatch_storage_retry_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
entry=m.sha(P/'dispatch_storage_retry_once.py')
a=dict(approved=True,direct_human_reply_received=True,scope='teacher1337_sequence0005_local_storage_interruption_retry_once',execution_count=1,dispatcher_SHA=entry,preparation_SHA=m.PREP_SHA,manifest_SHA=m.MANIFEST_SHA,source_entry_SHA=m.ENTRY_SHA,sequence='0005',seed=1337,local_lossless_storage_only=True,no_numerical_model_or_cross_host_execution=True,preserve_original7_and_interrupted_database_and_journal=True,no_new_CPU_RAM_thread_affinity_or_GPU_limits=True,automatic_retry=False)
checks=[];m.validate_authority(a,entry);checks.append('synthetic exact single-retry authority accepted without execution')
for k,v in [('approved',False),('direct_human_reply_received',False),('scope','other'),('execution_count',2),('dispatcher_SHA','0'*64),('preparation_SHA','0'*64),('manifest_SHA','0'*64),('source_entry_SHA','0'*64),('sequence','0004'),('seed',3407),('local_lossless_storage_only',False),('no_numerical_model_or_cross_host_execution',False),('preserve_original7_and_interrupted_database_and_journal',False),('no_new_CPU_RAM_thread_affinity_or_GPU_limits',False),('automatic_retry',True)]:
 bad=copy.deepcopy(a);bad[k]=v
 try:m.validate_authority(bad,entry)
 except AssertionError:checks.append(k+' rejected')
 else:raise AssertionError(k)
prep=json.loads((P/'preparation.json').read_bytes());old=Path(prep['retry_of_original_preparation']['path']).parent
assert (P/'run_storage_once.py').read_bytes()==(old/'run_storage_once.py').read_bytes();checks.append('complete original storage entry byte identical')
original=json.loads(Path(prep['retry_of_original_preparation']['path']).read_bytes())
for k in original:
 if k=='at':continue
 assert prep[k]==original[k],k
checks.append('all original compactor/input/output capacity and verifier fields unchanged')
manifest=json.loads((P/'current-storage-series-source-aware-manifest.json').read_bytes());prior=json.loads(Path(manifest['previous_current_manifest']['path']).read_bytes())
left={r['sequence']:r for r in prior['entries']};right={r['sequence']:r for r in manifest['entries']};assert len(left)==len(right)==17 and set(left)==set(right)
assert all(left[k]==right[k] for k in left if k!='0005');checks.append('all16 other source rows remain byte-value equal')
assert right['0005']['entry']==m.ref(P/'run_storage_once.py') and right['0005']['preparation']==m.ref(P/'preparation.json');checks.append('0005 current row strictly points to separate new source-bound folder')
def fns(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.FunctionDef)}
assert fns(P/'collect_local_storage_once.py')['collect']==fns(old.parent/'collect_local_storage_once.py')['collect'];checks.append('entire original final collector function AST unchanged')
assert fns(P/'advance_source_aware_storage.py')['completed_storage']==fns(old.parent/'advance_one_local_storage_once.py')['completed_storage'];checks.append('entire original terminal stage evaluator function AST unchanged')
assert "assert result.get('next_sequence') != '0005'" in (P/'advance_source_aware_storage.py').read_text();checks.append('generic advancer explicitly refuses interrupted0005 retry')
assert not (P/'launch.json').exists() and not (P/'once-request.json').exists() and not (P/'attempt-once').exists();checks.append('no new real attempt or source-format conversion executed')
r=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,dispatcher=m.ref(P/'dispatch_storage_retry_once.py'),new_real_storage_or_numerical_or_remote_calls=0,synthetic_authority_not_real_permission=True)
with (P/'software-controls.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
print(json.dumps(r))
