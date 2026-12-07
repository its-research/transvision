from pathlib import Path
import sys,json,copy,datetime,hashlib,ast
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse');C=D/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate';P=C/'explicit-verification-chain-v1';sys.path.insert(0,str(P))
import run_mixed_teacher_numeric as driver
import join_mixed_teacher_numeric as joiner
manifest=P/'candidate-input-manifest.json';digest=driver.sha(manifest);data=driver.read_manifest(manifest,digest);checks=[{'name':'actual_46_sequence_candidate_manifest_admitted','passed':True}]
pkg=Path('/Volumes/Data/test/recover-before-fuse/teacher3407-authorized-replacement-20261021/full-independent-inputs/runtime-and-references.tar.gz')
for i,source in enumerate((driver.OLD,driver.NEW)):
 root=P/('source-stage-'+str(i));expectation=driver.stage_frozen_runtime(pkg,root,data['source_bindings'],source)
 assert expectation==data['source_expectation_sha256_by_producer'][source]
 assert driver.sha(root/'verify_portable_sequence_targets_candidate.py')==driver.ENTRY_SHA
 assert driver.sha(root/'independent-storage-v2/compact_teacher_live_reader.py')==driver.READER_SHA
 checks.append({'name':'actual_full_frozen_runtime_SHA_stage_with_explicit_overlay_'+source,'passed':True,'expected_source_manifest_sha256':expectation})
plan=data['published_plan'];ps=hashlib.sha256(joiner.canonical(plan)).hexdigest();factor=joiner.EXPECTED_FACTOR_ROWS
reference={'checkpoint_sha256':plan['checkpoint']['sha256'],'final_model_sha256':plan['final_refit_model_sha256'],'numeric_reference_admission_sha256':plan['numeric_reference_admission_sha256'],'submitted_plan_sha256':ps,'per_sequence_rows':factor,'reference_rows':223355}
reports=[]
for rec in data['rows']:
 sid=rec['sequence_id'];source=rec['source_task'];expect=data['source_expectation_sha256_by_producer'][source];db=next(x for x in rec['storage']['members'] if x['path'].endswith('.sqlite'));n={'database_sha256':db['sha256'],'events':rec['serialized_counts']['events'],'labels':rec['serialized_counts']['labels'],'atol':1e-8,'rtol':1e-8,'full_real_teacher_target_admission':False,'max_abs_error':0.0,'actual_selected_operations':[],'actual_selected_charged_steps':[]}
 for k in ['all_raw_probe_root_support_and_exclusive_mass_verified','all_18_features_and_signed_targets_independently_recomputed','all_probe_operations_and_charged_steps_reconstructed']:n[k]=True
 tr=dict(n,kind='rbf_independent_exclusive_teacher_search_trajectory_checks_v1_compact_storage_v2')
 for k in ['all_initial_live_states_and_archived_prefix_counts_reconstructed','all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed','all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed']:tr[k]=True
 n['kind']='rbf_independent_exclusive_teacher_raw_probe_numeric_checks_v1_compact_storage_v2'
 reports.append({'sequence_id':sid,'source_task':source,'collection_task':driver.NEW,'rank':rec['rank'],'manifest_sha256':digest,'archive_sha256':rec['archive_sha256'],'driver_sha256':data['driver_pins']['run_mixed_teacher_numeric.py'],'submitted_plan_sha256':ps,'original_frozen_entry_sha256':driver.ORIGINAL_ENTRY_SHA,'verification_entry_sha256':driver.ENTRY_SHA,'verification_reader_sha256':driver.READER_SHA,'original_input_manifest_sha256':driver.ORIGINAL_MANIFEST_SHA,'oracle_sources':dict(joiner.PINS),'scientific_acceptance':False,'full46_teacher_accepted':False,'priority_training_admitted':False,'source_provenance':{'source_task':source,'exact_source_model_cache_protocol_binding':True,'runtime_source_files':len(data['source_bindings']['expected_runtime_sources_by_producer'][source])},'source_expectation_sha256':expect,'database_sha256':db['sha256'],'events':n['events'],'numeric':n,'trajectory':tr,'native_streams':{'all_original_streams_and_commit_chains_verified':True,'sequence_id':sid,'events':n['events'],'labels':n['labels'],'database_sha256':db['sha256'],'runtime_source_expectation_sha256':expect},'factor_entry_sha256':joiner.FACTOR_ENTRY_SHA,'original_factors':{'sequence_id':sid,'database_sha256':db['sha256'],'atol':1e-4,'rtol':1e-4,'max_abs_error':0.0,'factor_oracle_sha256':joiner.PINS['factors.py'],'reference_binding':reference,'rows':factor[sid]}})
result=joiner.join(reports,data,digest);assert len(result['sequences'])==46 and result['events']==7445 and result['factor_rows']==223355
checks.append({'name':'synthetic_complete46_metadata_join','passed':True,'scientific_acceptance':False})
cases=[('missing_sequence',lambda rs:rs.pop()),('duplicate_sequence',lambda rs:rs.__setitem__(1,copy.deepcopy(rs[0]))),('old_reader_spoof',lambda rs:rs[0]['oracle_sources'].__setitem__('compact_teacher_live_reader.py','5926f1bcd4a2b493040cf0cbc2054be15a77efce560c7f10e67360f4c09616b7')),('wrong_entry',lambda rs:rs[0].__setitem__('verification_entry_sha256',driver.ORIGINAL_ENTRY_SHA)),('wrong_original_manifest',lambda rs:rs[0].__setitem__('original_input_manifest_sha256','0'*64)),('weakened_semantic_tolerance',lambda rs:rs[0]['numeric'].__setitem__('atol',1e-7)),('weakened_factor_tolerance',lambda rs:rs[0]['original_factors'].__setitem__('atol',1e-3)),('wrong_factor_count',lambda rs:rs[0]['original_factors'].__setitem__('rows',0)),('wrong_label_count',lambda rs:rs[0]['numeric'].__setitem__('labels',-1)),('wrong_producer',lambda rs:rs[0].__setitem__('source_task','wrong')),('false_causal_gate',lambda rs:rs[0]['trajectory'].__setitem__('all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed',False)),('false_native_gate',lambda rs:rs[0]['native_streams'].__setitem__('all_original_streams_and_commit_chains_verified',False))]
for name,change in cases:
 rs=copy.deepcopy(reports);change(rs)
 try:joiner.join(rs,data,digest)
 except AssertionError:checks.append({'name':'reject_'+name,'passed':True})
 else:raise AssertionError('accepted tamper '+name)
# All original report-loop assertions survive, with only the explicit verifier entry identity split.
F=D/'teacher-a100-numeric-migration-20261026/incremental-collector-source-preflight-v2-20261027/driver'
def assertions(path):
 t=ast.parse(path.read_text());f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='join');loop=next(n for n in f.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='reports');return [ast.dump(n,include_attributes=False) for n in ast.walk(loop) if isinstance(n,ast.Assert)]
a=assertions(F/'join_mixed_teacher_numeric.py');b=assertions(P/'join_mixed_teacher_numeric.py')
a=[x.replace("id='ENTRY_SHA'","id='ORIGINAL_ENTRY_SHA'") for x in a];assert all(x in b for x in a) and len(a)==29 and len(b)==30
checks.append({'name':'all_original_29_per_report_assertions_retained_plus_explicit_source_assertion','passed':True})
out={'at':datetime.datetime.now().astimezone().isoformat(),'kind':'offline_source_stage_and_join_guard_checks_not_numerical_qualification','checks':checks,'all_passed':True,'synthetic_report_values_not_real_numeric_results':True,'numerical_execution':False,'full46_accepted':False,'teacher_modified':False,'deployment_ready':False,'remaining':['8-event original/cached numerical terminal collection','Linux candidate entry import/runtime qualification','Candidate full46 deployment authority and fresh resource admission','Actual46 sequence independent reports and strict join']}
with (P/'offline-source-stage-and-join-checks.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({'all_passed':True,'checks':len(checks),'original_per_report_assertions_retained':29,'numerical_execution':False,'deployment_ready':False}))
