"""Read exact already-approved0010 parse-source evidence, never numerical admission.

This candidate does not replace any original numeric predicate, manufacture the
legacy unchanged-oracle header, run a model/checker, or admit a whole cohort.
"""
from pathlib import Path,PurePosixPath
import hashlib,json,re
BASE=Path('/Volumes/Data/test/recover-before-fuse')
CONTRACT_NAME='sequence0010-payload-cache-retry-contract.json'
CONTRACT_SHA='a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
MANIFEST_SHA='49f39b5609ffea3cf248987f5b4e39bb30b598789395c763a27a7f7b7a5893a1'
RUNNER_SHA='767e373b5d9e94b1d8315a53f3da301c05eb133f55305e97d5b7837570ced5d7'
CONTROL_SHA='e14403e965ef1b58ab695663357a44eae65696dc1ad28441284d8dec619f3a80'
METHOD_SHA='63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'
CORE={
 'jumps_once.py':'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956',
 'original_source_binding.py':'ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e',
 'validate_runtime_synthetic.py':'063c4af3e1a90f011b8e4a4637201ee63fb9c76128c50515af1068fe302b4190',
 'synthetic_tree_fixture.py':'f2a9748172de9f174bd25b373d0016ad05f987a9d2a435c305455aa8435f0b53'}

def require(ok,message):
 if not ok:raise ValueError(message)

def contract_filename(sequence):
 require(sequence=='0010','unreviewed parser contract')
 return CONTRACT_NAME

def metadata_gate(contract_raw,report,optimization):
 require(hashlib.sha256(contract_raw).hexdigest()==CONTRACT_SHA,'contract identity')
 c=json.loads(contract_raw)
 require(c['kind']=='real_teacher_sequence0010_jumps_once_retry_numeric_contract_v1','contract kind')
 require(c['sequence_id']==report['sequence_id']=='0010' and c['seed']==report['seed']==1337,'sequence or seed')
 require(c['task_id']==report['task_id']=='da292c8e4a084b689f8b1daedbc42cbd','producer')
 require(report['contract_sha256']==CONTRACT_SHA,'report contract')
 require(report.get('original_six_checks_complete_with_source_bound_parser') is True,'scoped parser protocol')
 require(report.get('unchanged_six_oracles_complete') is not True,'do not fabricate legacy protocol')
 require(c['runner']['sha256']==RUNNER_SHA,'approved runner identity')
 require(set(c['optimization_sources'])==set(CORE),'only reviewed source files')
 for name,sha in CORE.items():
  require(c['optimization_sources'][name]['sha256']==sha and c['optimization_sources'][name]['name']==name,'core source identity')
 require(optimization['source_SHA']==c['optimization_sources'],'source proof identities')
 require(optimization['complete0078_control']==c['optimization']['complete0078_control'],'complete0078 binding')
 require(c['optimization']['complete0078_control']['sha256']==CONTROL_SHA,'reviewed complete control')
 require(optimization['semantic_ATOL_RTOL']==[1e-8,1e-8],'original semantics')
 require(optimization['original_numeric_arithmetic_unchanged'] is True,'independent arithmetic')
 require(optimization['no_target_or_tree_validation_results_cached'] is True,'no validated-result cache')
 st=optimization['stats'];calls,completed,rows=(st[k] for k in ('verification_calls','full_tree_verifications_completed','prefix_rows_submitted_for_per_tree_parse'))
 require(all(type(v) is int for v in (calls,completed,rows)) and calls==completed>0 and rows>=calls,'completed verification accounting')
 require(st['numeric_results_cached'] is False and st['tree_validation_cached'] is False,'results must be recomputed')
 t=st['transformation']
 require(t['original_method_source_sha256']==METHOD_SHA,'frozen method source')
 require(t['reverse_transform_full_AST_equals_original'] is True,'invertible parser-only transform')
 require(t['original_assert_count']==t['candidate_assert_count']==12,'all frozen tree checks')
 require((t['repeated_ancestor_parse_sites'],t['current_parse_sites'],t['added_per_tree_parse_map'])==(2,1,1),'exact parser edit scope')
 require(t['all_numeric_expressions_and_traversal_statements_unchanged'] is True,'unchanged arithmetic and traversal')
 require(bool(re.fullmatch('[0-9a-f]{64}',t['generated_method_source_sha256'])),'generated source digest')
 # This generated digest is recorded, not compared across Python AST printers.
 return dict(protocol='source_bound_per_tree_jumps_parse_once_v1',sequence='0010',contract_sha256=CONTRACT_SHA,
  verification_calls=calls,verified_tree_calls=completed,prefix_rows_submitted=rows,
  generated_method_source_sha256=t['generated_method_source_sha256'],cross_Python_generated_source_digest_equality_required=False,
  original_numeric_predicates_not_replaced=True,numerical_or_full_teacher_admission=False)

def read_collected_source(root,pins):
 root=Path(root).absolute();require(root.is_relative_to(BASE),'external experiment root')
 def raw(name,expected_sha=None):
  part=PurePosixPath(name);require(not part.is_absolute() and '..' not in part.parts,'relative evidence path')
  f=root/str(part);require(not any(p.is_symlink() for p in [f,*f.parents]),'ordinary evidence')
  require(name in pins,'registered collected file pin')
  data=f.read_bytes();h=hashlib.sha256(data).hexdigest()
  require(len(data)==pins[name]['bytes'] and h==pins[name]['sha256'],'collected file bytes')
  if expected_sha is not None:require(h==expected_sha,'reviewed source bytes')
  return data
 cp=raw(CONTRACT_NAME,CONTRACT_SHA);c=json.loads(cp)
 manifest=json.loads(raw('source-stage-manifest.json',MANIFEST_SHA))
 require(manifest['sequence']=='0010' and manifest['file_count']==len(manifest['files'])==20,'original complete source stage')
 require(sum(r['bytes'] for r in manifest['files'])==manifest['total_bytes']==186891,'stage bytes')
 for row in manifest['files']:
  b=raw(row['name'],row['sha256']);require(len(b)==row['bytes'],'manifest member length')
 report=json.loads(raw('output/verification/sequence-numeric-result.json'))
 optimization=json.loads(raw('output/verification/structural-parse-optimization.json'))
 result=metadata_gate(cp,report,optimization)
 proof=c['optimization']['complete0078_control'];control=json.loads(raw(proof['name'],CONTROL_SHA))
 require(control['events']==40 and control['labels']==26352 and control['all_label_results_and_full_summary_exact'] is True,'complete control scope')
 require(control['new_qualified_sequences']==0,'control does not qualify another sequence')
 pre=json.loads(raw('preflight-complete.json'))
 require(pre['actual_container_exit_code']==0 and pre['actual_docker_wait_exit_code']==0,'original preflight terminal')
 observed=json.loads(pre['stdout'].splitlines()[-1])
 require(observed['real_sequence_numeric_oracle_called'] is False and observed['model_forward_executed'] is False,'source and synthetic preflight only')
 require(observed['candidate_synthetic_control']['synthetic_candidate_checks_passed'] is True,'same-runtime parser source controls')
 require(observed['original_input_files_current_SHA']==32692 and observed['whole_schedule_order_and_SHA_passed'] is True,'original input and schedule admission')
 result.update(collected_source_files_verified=True,same_runtime_synthetic_preflight_verified=True,legacy_headers_rewritten=False,
  all_original_six_numeric_predicates_still_required=True,original_factor_predicates_still_required=True,
  source_and_platform_large_file_checks_not_refreshed_by_this_reader=True)
 return result
