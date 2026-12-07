"""Expose the output/consumer contract gap before an unused parser entry runs.
Only source AST and clearly marked scalar fixtures are inspected; no real report
is rewritten, no checker/model is replayed and no numerical gate is relaxed.
"""
from pathlib import Path
import ast,datetime,hashlib,json
P=Path(__file__).resolve().parent.parent;HERE=Path(__file__).resolve().parent
A=P/'audit_collected_teacher1337_receipt.py';Q=P/'prefix-jumps-once-candidate/sequence0010-preparation';T=P/'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0057'
def ref(p):
 p=Path(p).resolve();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
source=A.read_text();tree=ast.parse(source)
semantic=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='semantic_gates')
asserts=[n for n in ast.walk(semantic) if isinstance(n,ast.Assert) and ast.unparse(n.test)=="report['unchanged_six_oracles_complete'] is True"]
assert len(asserts)==1
code=compile(ast.fix_missing_locations(ast.Module(body=asserts,type_ignores=[])),'original_legacy_protocol_assertion_fixture_only','exec')
exec(code,{'report':{'unchanged_six_oracles_complete':True}})
try:exec(code,{'report':{'original_six_checks_complete_with_source_bound_parser':True}})
except KeyError:changed_protocol_rejected=True
else:raise AssertionError('legacy contract unexpectedly accepts changed protocol fixture')
runner=Q/'run_sequence0010_payload_cache_retry.py';rt=ast.parse(runner.read_text());keywords={n.arg:n.value for n in ast.walk(rt) if isinstance(n,ast.keyword) and n.arg in ['original_six_checks_complete_with_source_bound_parser','unchanged_six_oracles_complete']}
assert ast.literal_eval(keywords['original_six_checks_complete_with_source_bound_parser']) is True and 'unchanged_six_oracles_complete' not in keywords
original_audit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit');assign=next(n for n in ast.walk(original_audit) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='cp' for x in n.targets))
expected=eval(compile(ast.Expression(assign.value),'original_contract_filename_rule','eval'),{'root':Path('/fixture'),'sid':'0010'})
actual=Q/'sequence0010-payload-cache-retry-contract.json';assert expected.name!=actual.name
contract=json.loads(actual.read_bytes());assert contract['optimization']['full0010_repair_not_yet_proven'] and contract['resources']['wall_seconds']==14400
old0057=T/'run_first0057_complete_cache_candidate.py';oldtree=ast.parse(old0057.read_text());assert any(isinstance(n,ast.keyword) and n.arg=='unchanged_six_oracles_complete' and isinstance(n.value,ast.Constant) and n.value.value is True for n in ast.walk(oldtree))
result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='current0010_scoped_parse_and_legacy_collected_audit_contract_review_v1',original_consumer=ref(A),current_approved_unexecuted0010_contract=ref(actual),current0010_runner=ref(runner),current0010_collector=ref(Q/'collect_retry0010_once.py'),actual_original_legacy_assertion=ast.get_source_segment(source,asserts[0]),old_scalar_fixture_accepted=True,new_declared_protocol_scalar_fixture_rejected_without_legacy_header_fabrication=changed_protocol_rejected,legacy_contract_filename_expected=expected.name,current0010_contract_filename=actual.name,contract_filename_mismatch=True,current_baseline0057_runner=ref(old0057),baseline0057_original_protocol_remains_compatible=True,existing_current_runners_or_consumer_modified=False,physical_or_real_report_checker_not_run=True,numerical_or_model_oracle_not_called=True,full0010_acceptance_not_proven=True,requires_before0010_first_stage=['versioned source-aware report audit for exact approved0010 contract and parser files, preserve every original numeric assertion','support exact0010 contract filename without manufacturing legacy headers','exercise source/protocol and relaxed-tolerance rejection controls before any real report join'],unstarted_parser_adoption_not_rolled_out=True,live0080_and3090_and_other_tasks_unchanged=True,original_semantic_ATOL_RTOL=[1e-8,1e-8],original_factor_ATOL_RTOL=[1e-4,1e-4],source_publication_or_task_calls=0,goal_complete=False)
with (HERE/'source-protocol-compatibility-review.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({k:result[k] for k in ['contract_filename_mismatch','new_declared_protocol_scalar_fixture_rejected_without_legacy_header_fabrication','baseline0057_original_protocol_remains_compatible','numerical_or_model_oracle_not_called','unstarted_parser_adoption_not_rolled_out']}))
