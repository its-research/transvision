"""Source identity and frozen-oracle gate checks; performs no numerical replay."""
from pathlib import Path
from datetime import datetime
import ast,hashlib,json
P=Path(__file__).resolve().parent;OLD=P.parent/'first0030-complete-numeric-preparation';R=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
original=json.loads((OLD/'first0030-complete-cache-candidate-contract.json').read_text());candidate=json.loads((P/'candidate-contract.json').read_text())
for k in set(original)-{'runner','scope'}:assert candidate[k]==original[k],k
assert candidate['resources']==original['resources'] and candidate['expected_events']==148
assert candidate['trajectory_isolation']['requires_separate_human_authorization'] is True
assert candidate['trajectory_isolation']['partial_reports_reused'] is False
assert candidate['trajectory_isolation']['worker_sha256']==sha(P/'trajectory_worker.py')
assert candidate['trajectory_isolation']['bridge_sha256']==sha(P/'isolated_trajectory_bridge.py')
assert candidate['runner']['sha256']==sha(P/candidate['runner']['name'])
for name in ('isolated_trajectory_bridge.py','trajectory_worker.py','run_first0030_isolated_trajectory_candidate.py','prepare_candidate.py','test_isolated_trajectory.py','test_frozen_driver_bridge.py'):
 compile((P/name).read_text(),name,'exec')
manifest=json.loads((OLD/'sources.json').read_text());assert len(manifest['files'])==51
for name,spec in manifest['files'].items():
 f=R/name;assert f.is_file() and f.stat().st_size==spec['bytes'] and sha(f)==spec['sha256'],name
traj=R/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py';source=traj.read_text();tree=ast.parse(source)
func=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_database')
assert [x.arg for x in func.args.args]==['path','expected_sha256','progress']
for token in ('previous, catalog, memberships, owners = {}, {}, {}, {}','factor_hash = hashlib.sha256()',"assert catalog == final_catalog and memberships == sql_members", "assert {h for h, in db.execute('SELECT sha FROM priority_probe_witnesses')} == refs"):
 assert token in source
worker=ast.parse((P/'trajectory_worker.py').read_text());calls=[n for n in ast.walk(worker) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='verify_database']
assert len(calls)==1 and isinstance(calls[0].func.value,ast.Subscript)
old_runner=(OLD/'run_first0030_complete_cache_candidate.py').read_text();new_runner=(P/candidate['runner']['name']).read_text()
def driver_calls(s):
 return [ast.dump(x,include_attributes=False) for x in ast.walk(ast.parse(s)) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='verify_sequence']
assert driver_calls(old_runner)==driver_calls(new_runner) and len(driver_calls(new_runner))==1
local=json.loads((P/'local-synthetic-bridge-controls.json').read_text());driver=json.loads((P/'frozen-driver-synthetic-controls.json').read_text())
assert local['all_checks_passed'] and driver['all_checks_passed'] and len(local['checks'])==17 and len(driver['checks'])==4
assert local['bridge_sha256']==candidate['trajectory_isolation']['bridge_sha256'] and local['worker_sha256']==candidate['trajectory_isolation']['worker_sha256']
assert local['fixture_only'] and driver['fixture_only'] and not driver['actual_trajectory_oracle_executed']
report={'at':datetime.now().astimezone().isoformat(),'candidate_contract_SHA':sha(P/'candidate-contract.json'),'candidate_runner_SHA':candidate['runner']['sha256'],'worker_SHA':candidate['trajectory_isolation']['worker_sha256'],'bridge_SHA':candidate['trajectory_isolation']['bridge_sha256'],'original_contract_identity_SHA':sha(OLD/'first0030-complete-cache-candidate-contract.json'),'all51_frozen_sources_SHA_verified':True,'original_driver_verify_sequence_AST_unchanged':True,'original_complete_trajectory_source_SHA':sha(traj),'trajectory_cross_event_and_witness_coverage_retained':True,'old_contract_fields_other_than_runner_and_scope_equal':True,'original_resources_and_tolerances_unchanged':True,'local_synthetic_bridge_checks':17,'actual_frozen_aggregator_synthetic_checks':4,'local_controls_sha256':sha(P/'local-synthetic-bridge-controls.json'),'frozen_driver_controls_sha256':sha(P/'frozen-driver-synthetic-controls.json'),'Linux_candidate_not_executed':True,'actual_original_oracle_or_0030_not_executed':True,'actual_original_linux_data_equivalence_pending':True,'source_packaging_and_resource_preflight_pending':True,'new_execution_requires_separate_human_authorization':True,'numeric_qualification':False,'scientific_acceptance':False}
out=P/'source-and-fixture-controls-summary.json'
with out.open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'checks':21,'frozen_sources':51,'real_replay':False}))
