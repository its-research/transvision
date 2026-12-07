"""Generate a source-only candidate; never stage or execute real data."""
from pathlib import Path
import ast,hashlib,json
P=Path(__file__).resolve().parent
OLD=P.parent/'first0030-complete-numeric-preparation'
original=OLD/'run_first0030_complete_cache_candidate.py'
old_contract=OLD/'first0030-complete-cache-candidate-contract.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(original)=='b5e983f633c1170d072e586c038b642a01940a28bee4fb19ade0db6b60b7a476'
assert sha(old_contract)=='e7bd51b14049154230771d45b2734ea9f14b57fb124f40d360e7d327f8a8f89a'
text=original.read_text()
needle="""            with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                assert transport.open_count >= 6
"""
replacement="""            with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                isolation = contract['trajectory_isolation']
                assert sha(Path(__file__)) == contract['runner']['sha256']
                worker_path = ordinary('/job/trajectory_worker.py')
                bridge_path = ordinary('/job/isolated_trajectory_bridge.py')
                assert sha(worker_path) == isolation['worker_sha256']
                assert sha(bridge_path) == isolation['bridge_sha256']
                bridge_spec = importlib.util.spec_from_file_location('isolated_trajectory_bridge', bridge_path)
                bridge_module = importlib.util.module_from_spec(bridge_spec)
                bridge_spec.loader.exec_module(bridge_module)
                original_trajectory = refs['trajectory'].verify_database
                assert original_trajectory.__name__ == 'verify_database'
                assert Path(original_trajectory.__code__.co_filename).resolve() == Path(refs['trajectory'].__file__).resolve()
                bridge = bridge_module.IsolatedTrajectory(refs['trajectory'], database=database,
                    database_sha=sealed['decoded_sha256'], contract_path=contract_path,
                    contract_sha=expected_sha, manifest_sha=contract['metadata']['sources']['sha256'],
                    worker_path=worker_path, worker_sha=isolation['worker_sha256'], output=output)
                with bridge.install():
                    result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                assert bridge.calls == 1 and bridge.completed and bridge.child_open_count >= 1
                assert transport.open_count >= 5 and transport.open_count + bridge.child_open_count >= 6
                assert sha(worker_path) == isolation['worker_sha256'] and sha(bridge_path) == isolation['bridge_sha256']
"""
assert text.count(needle)==1
candidate=text.replace(needle,replacement)
assert candidate.replace(replacement,needle)==text
old_ast=ast.parse(text);new_ast=ast.parse(candidate)
def calls(t):
 return [ast.dump(x,include_attributes=False) for x in ast.walk(t) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='verify_sequence']
assert calls(old_ast)==calls(new_ast) and len(calls(new_ast))==1
runner=P/'run_first0030_isolated_trajectory_candidate.py'
with runner.open('x') as f:f.write(candidate)
contract=json.loads(old_contract.read_text())
assert contract['runner']['sha256']==sha(original)
contract['runner']={'name':runner.name,'bytes':runner.stat().st_size,'sha256':sha(runner)}
contract['trajectory_isolation']={'kind':'one_fresh_process_for_entire_unchanged_frozen_trajectory_oracle',
 'worker_sha256':sha(P/'trajectory_worker.py'),'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),
 'original_runner_sha256':sha(original),'original_contract_sha256':sha(old_contract),
 'original_driver_verify_sequence_call_AST_unchanged':True,'same_148_events_same_order':True,
 'partial_reports_reused':False,'new_CPU_RAM_threads_limits':False,'automatic_retry':False,'requires_separate_human_authorization':True}
contract['scope']='Candidate retry for the complete original 0030 teacher numerical qualification: original 148 events, all six frozen oracles, original input, model, budgets and tolerances; only the full trajectory oracle uses a fresh process. Requires separate human authorization and current resource admission. No partial trajectory or recovered report is substituted.'
output=P/'candidate-contract.json'
with output.open('x') as f:json.dump(contract,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({'candidate_runner':str(runner),'runner_sha256':sha(runner),'contract_sha256':sha(output),'worker_sha256':sha(P/'trajectory_worker.py'),'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),'original_driver_call_AST_equal':True,'only_known_block_changed':True,'real_execution':False}))
