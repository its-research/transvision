"""Join complete mixed-producer frozen numeric reports; retain scientific gates."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,math,datetime
from run_mixed_teacher_numeric import read_manifest,sha,OLD,NEW,ENTRY_SHA,ORIGINAL_ENTRY_SHA,ORIGINAL_MANIFEST_SHA,READER_SHA
from validate_mixed_teacher_receipt import EXPECTED_FACTOR_ROWS
from run_mixed_teacher_numeric import JUMPS_SHA,JUMPS_SCOPE_SHA
PINS={
 'oracle.py':'686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78',
 'trajectory.py':'6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b',
 'compact_teacher_live_reader.py':'42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720',
 'compact_teacher_live_oracle_adapter.py':'3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8',
 'native_rows.py':'9be1b2f98ec1fe84b1ae332dfe9d7a192f259e99d868f1263a0301b3e8ddc8c3',
 'factors.py':'e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc'}
FACTOR_ENTRY_SHA='4d404714c00911f8c9e230562d32073d4a4b9dc9d44aec5fff2f1e6cbb3d4892'
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def finite_nonnegative(x):assert isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0

def validate_optimization_report(report):
 s=report['structural_optimization']
 assert s['kind']=='teacher3407_jumps_once_structure_v1'
 assert s['jumps_sha256']==JUMPS_SHA and s['helper_sha256']==JUMPS_SCOPE_SHA
 assert s['frozen_oracle_sha256']==PINS['oracle.py']
 assert s['frozen_tree_sha256']=='24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
 assert s['numeric_results_cached'] is s['tree_validation_cached'] is False
 assert s['independent_numeric_recomputation_preserved'] is True
 assert s['semantic_ATOL_RTOL']==[1e-8,1e-8]
 p=s['transformation'];assert p['reverse_transform_full_AST_equals_original'] is True
 assert p['all_numeric_expressions_and_traversal_statements_unchanged'] is True
 assert p['original_assert_count']==p['candidate_assert_count']==12
 assert p['original_method_source_sha256']=='63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'
 assert p['repeated_ancestor_parse_sites']==2 and p['current_parse_sites']==1 and p['added_per_tree_parse_map']==1
 c=s['counts'];assert c['tree_verifications_started']==c['tree_verifications_completed']>0
 assert type(c['prefix_rows']) is int and c['prefix_rows']>=c['tree_verifications_completed']
 assert s['current_phase']=='completed' and set(s['label_counts'])=={'numeric','trajectory'}
 for phase in ('numeric','trajectory'):
  labels=s['label_counts'][phase]
  assert type(labels['started']) is int and type(labels['completed']) is int
  assert labels['started']==labels['completed']==report[phase]['labels']
 finite_nonnegative(s['wall_seconds']);finite_nonnegative(s['CPU_seconds'])

def join(reports,data,manifest_sha):
 assert len(data['rows'])==len(reports)==46
 records={r['sequence_id']:r for r in data['rows']};assert len(records)==46
 expected={}
 for event in data['events']['events']:expected.setdefault(event['sequence_id'],[]).append(event)
 assert set(records)==set(expected) and sum(map(len,expected.values()))==7445
 plan=data['published_plan'];plan_sha=hashlib.sha256(canonical(plan)).hexdigest();reference=None;seen=set();source_counts={OLD:0,NEW:0};labels=0
 rows_by_sid={r['sequence_id']:r for rank in data['receipt']['ranks'] for r in rank['sequences']};factor_expected={sid:r['factor_parity']['expected_rows'] for sid,r in rows_by_sid.items()};assert factor_expected==EXPECTED_FACTOR_ROWS and sum(factor_expected.values())==223355
 for name,pin in PINS.items():assert data['verification_source_chain']['effective_runtime_files']['runtime/independent-storage-v2/'+name]==pin
 for r in reports:
  sid=r['sequence_id'];assert sid in records and sid not in seen;seen.add(sid);rec=records[sid];source=rec['source_task'];source_counts[source]+=1
  assert r['collection_task']==NEW and r['source_task']==source
  assert r['rank']==rec['rank']==sorted(expected).index(sid)%4
  assert r['manifest_sha256']==manifest_sha and r['archive_sha256']==rec['archive_sha256']
  assert r['driver_sha256']==data['driver_pins']['run_mixed_teacher_numeric.py'] and r['submitted_plan_sha256']==plan_sha
  assert r['original_frozen_entry_sha256']==ORIGINAL_ENTRY_SHA and r['oracle_sources']==PINS
  assert r['verification_entry_sha256']==ENTRY_SHA and r['verification_reader_sha256']==READER_SHA and r['original_input_manifest_sha256']==ORIGINAL_MANIFEST_SHA
  assert r['scientific_acceptance'] is False and r['full46_teacher_accepted'] is False and r['priority_training_admitted'] is False
  assert r['source_provenance']['source_task']==source and r['source_provenance']['exact_source_model_cache_protocol_binding'] is True
  assert r['source_provenance']['runtime_source_files']==len(data['source_bindings']['expected_runtime_sources_by_producer'][source])
  expectation=data['source_expectation_sha256_by_producer'][source];assert r['source_expectation_sha256']==expectation
  db=next(x for x in rec['storage']['members'] if x['path'].endswith('.sqlite'));assert r['database_sha256']==db['sha256']
  assert r['events']==len(expected[sid])==rec['serialized_counts']['events']
  n,tr=r['numeric'],r['trajectory']
  for x in (n,tr):
   assert x['database_sha256']==r['database_sha256'] and x['events']==r['events']
   assert x['atol']==x['rtol']==1e-8
   for k in ('all_raw_probe_root_support_and_exclusive_mass_verified','all_18_features_and_signed_targets_independently_recomputed','all_probe_operations_and_charged_steps_reconstructed'):assert x[k] is True
   assert x['full_real_teacher_target_admission'] is False;finite_nonnegative(x['max_abs_error'])
  assert n['kind']=='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2'
  assert tr['kind']=='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2'
  assert type(n['labels']) is int and n['labels']>=0 and n['labels']==tr['labels']==rec['serialized_counts']['labels'];labels+=n['labels']
  assert n['actual_selected_operations']==tr['actual_selected_operations'] and n['actual_selected_charged_steps']==tr['actual_selected_charged_steps']
  for k in ('all_initial_live_states_and_archived_prefix_counts_reconstructed','all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed','all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed'):assert tr[k] is True
  native=r['native_streams'];assert native['all_original_streams_and_commit_chains_verified'] is True
  assert native['sequence_id']==sid and native['events']==r['events'] and native['labels']==n['labels'] and native['database_sha256']==r['database_sha256']
  assert native['runtime_source_expectation_sha256']==expectation
  f=r['original_factors'];assert r['factor_entry_sha256']==FACTOR_ENTRY_SHA and f['factor_oracle_sha256']==PINS['factors.py']
  assert f['sequence_id']==sid and f['database_sha256']==r['database_sha256'] and f['atol']==f['rtol']==1e-4;finite_nonnegative(f['max_abs_error'])
  b=f['reference_binding'];assert b['checkpoint_sha256']==plan['checkpoint']['sha256'] and b['final_model_sha256']==plan['final_refit_model_sha256'] and b['numeric_reference_admission_sha256']==plan['numeric_reference_admission_sha256'] and b['submitted_plan_sha256']==plan_sha
  assert b['per_sequence_rows']==factor_expected and b['reference_rows']==223355 and f['rows']==factor_expected[sid]
  if reference is None:reference=b
  assert b==reference
  validate_optimization_report(r)
 assert seen==set(expected) and source_counts=={OLD:11,NEW:35}
 return {'kind':'complete_mixed_teacher_independent_numeric_join_v1','collection_task':NEW,'seed':3407,'world_size':4,'sequences':sorted(seen),'events':7445,'factor_rows':223355,'targets':labels,'producer_sequence_counts':source_counts,'full_46_sequence_target_and_search_trajectory_reports_joined':True,'all_native_streams_and_commit_chains_joined':True,'all_final_model_factor_reports_joined':True,'atol':1e-8,'rtol':1e-8,'manifest_sha256':manifest_sha,'submitted_plan_sha256':plan_sha,'oracle_sources':PINS,'original_input_manifest_sha256':ORIGINAL_MANIFEST_SHA,'verification_entry_sha256':ENTRY_SHA,'verification_reader_sha256':READER_SHA,'full_teacher_scientific_acceptance':False,'priority_training_admitted':False,'remaining':['Qualified dataset/cache/model and full causal trajectory admission','Explicit downstream priority/Linux admission gates']}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--manifest-sha256',required=True);ap.add_argument('--report-index',type=Path,required=True);ap.add_argument('--report-index-sha256',required=True);ap.add_argument('--report-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize and not a.output.exists()
 data=read_manifest(a.manifest,a.manifest_sha256);assert sha(a.report_index)==a.report_index_sha256;index=json.loads(a.report_index.read_bytes());assert len(index['reports'])==46
 paths=set();reports=[];proofs=[]
 for rec in index['reports']:
  relative=PurePosixPath(rec['path']);assert not relative.is_absolute() and '..' not in relative.parts
  path=(a.report_root/str(relative)).absolute();assert path not in paths;paths.add(path)
  assert not any(p.is_symlink() for p in [path,*path.parents])
  assert sha(path)==rec['sha256'];r=json.loads(path.read_bytes());assert rec['sequence_id']==r['sequence_id'];reports.append(r);proofs.append({'path':str(path),'sha256':rec['sha256']})
 result=join(reports,data,a.manifest_sha256)
 assert sha(a.manifest)==a.manifest_sha256 and sha(a.report_index)==a.report_index_sha256
 assert all(sha(Path(p['path']))==p['sha256'] for p in proofs)
 result.update(at=datetime.datetime.now().astimezone().isoformat(),reports=proofs,report_index_sha256=a.report_index_sha256,joiner_sha256=sha(Path(__file__)))
 with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({'sequences':46,'events':7445,'factor_rows':223355,'full46_numerical_reports_joined':True,'full_teacher_scientific_acceptance':False,'priority_training_admitted':False}))
if __name__=='__main__':main()
