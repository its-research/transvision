"""Synthetic source-evidence fixtures only: never a collected real0010 result."""
from pathlib import Path
import copy,hashlib,importlib.util,json,tempfile,datetime
P=Path(__file__).resolve().parent;Q=P.parent/'prefix-jumps-once-candidate/sequence0010-preparation'
spec=importlib.util.spec_from_file_location('candidate_source_reader',P/'scoped_parse_source_reader.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
cp=(Q/m.CONTRACT_NAME).read_bytes();c=json.loads(cp);manifest=json.loads((Q/'source-stage-manifest.json').read_bytes());cases=[]
report=dict(sequence_id='0010',seed=1337,task_id=c['task_id'],contract_sha256=m.CONTRACT_SHA,original_six_checks_complete_with_source_bound_parser=True)
t=dict(original_method_source_sha256=m.METHOD_SHA,generated_method_source_sha256='a'*64,reverse_transform_full_AST_equals_original=True,original_assert_count=12,candidate_assert_count=12,repeated_ancestor_parse_sites=2,current_parse_sites=1,added_per_tree_parse_map=1,all_numeric_expressions_and_traversal_statements_unchanged=True)
opt=dict(source_SHA=c['optimization_sources'],complete0078_control=c['optimization']['complete0078_control'],semantic_ATOL_RTOL=[1e-8,1e-8],original_numeric_arithmetic_unchanged=True,no_target_or_tree_validation_results_cached=True,stats=dict(verification_calls=2,full_tree_verifications_completed=2,prefix_rows_submitted_for_per_tree_parse=5,numeric_results_cached=False,tree_validation_cached=False,transformation=t))
assert m.metadata_gate(cp,report,opt)['original_numeric_predicates_not_replaced'];cases.append('synthetic_exact_scoped_source_metadata')
mutations=[('sequence',lambda r,o:r.update(sequence_id='0029')),('producer',lambda r,o:r.update(task_id='wrong')),('contract',lambda r,o:r.update(contract_sha256='0'*64)),('missing_scope',lambda r,o:r.pop('original_six_checks_complete_with_source_bound_parser')),('legacy_header_fabrication',lambda r,o:r.update(unchanged_six_oracles_complete=True)),('relaxed_tolerance',lambda r,o:o.update(semantic_ATOL_RTOL=[1e-6,1e-6])),('missing_checks',lambda r,o:o['stats'].update(full_tree_verifications_completed=1)),('numeric_cache',lambda r,o:o['stats'].update(numeric_results_cached=True)),('tree_cache',lambda r,o:o['stats'].update(tree_validation_cached=True)),('wrong_method',lambda r,o:o['stats']['transformation'].update(original_method_source_sha256='0'*64)),('dropped_assertion',lambda r,o:o['stats']['transformation'].update(candidate_assert_count=11)),('noninvertible',lambda r,o:o['stats']['transformation'].update(reverse_transform_full_AST_equals_original=False))]
for name,fn in mutations:
 r,o=copy.deepcopy((report,opt));fn(r,o)
 try:m.metadata_gate(cp,r,o)
 except (ValueError,KeyError):cases.append(name+' rejected')
 else:raise AssertionError(name)
with tempfile.TemporaryDirectory(dir=P,prefix='source-fixture-only-') as td:
 root=Path(td);pins={}
 def put(name,b):
  f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b);pins[name]=dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 for row in manifest['files']:put(row['name'],Path(row['source']).read_bytes())
 put('source-stage-manifest.json',(Q/'source-stage-manifest.json').read_bytes())
 put('output/verification/sequence-numeric-result.json',json.dumps(report).encode());put('output/verification/structural-parse-optimization.json',json.dumps(opt).encode())
 pre=dict(actual_container_exit_code=0,actual_docker_wait_exit_code=0,stdout=json.dumps(dict(real_sequence_numeric_oracle_called=False,model_forward_executed=False,candidate_synthetic_control=dict(synthetic_candidate_checks_passed=True),original_input_files_current_SHA=32692,whole_schedule_order_and_SHA_passed=True)))
 put('preflight-complete.json',json.dumps(pre).encode())
 assert m.read_collected_source(root,pins)['numerical_or_full_teacher_admission'] is False;cases.append('complete_synthetic_source_fixture_read_no_numeric_admission')
 for name in ['output/verification/structural-parse-optimization.json','runtime/jumps_once.py']:
  wrong=copy.deepcopy(pins);wrong.pop(name)
  try:m.read_collected_source(root,wrong)
  except ValueError:cases.append('missing_'+name+' rejected')
  else:raise AssertionError(name)
 old=pre['stdout'];bad=json.loads(old);bad['candidate_synthetic_control']['synthetic_candidate_checks_passed']=False;pre['stdout']=json.dumps(bad);put('preflight-complete.json',json.dumps(pre).encode())
 try:m.read_collected_source(root,pins)
 except ValueError:cases.append('failed_runtime_source_control rejected')
 else:raise AssertionError('bad preflight accepted')
result=dict(at=datetime.datetime.now().astimezone().isoformat(),reader_sha256=hashlib.sha256((P/'scoped_parse_source_reader.py').read_bytes()).hexdigest(),cases=cases,all_controls_passed=True,synthetic_fixtures_only=True,real0010_or_model_or_numeric_oracle_not_run=True,original_numeric_audit_or_joiner_not_modified=True,real_collected0010_receipt_available=False,source_metadata_only_no_scientific_acceptance=True,scope_whitelist_only_approved0010=True,requires_versioned_original_numeric_predicate_and_index_join_integration=True)
with (P/'source-reader-offline-controls.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(dict(controls_passed=len(cases),only_synthetic_source_metadata=True,real_numeric_admission=False,original_consumers_modified=False)))
