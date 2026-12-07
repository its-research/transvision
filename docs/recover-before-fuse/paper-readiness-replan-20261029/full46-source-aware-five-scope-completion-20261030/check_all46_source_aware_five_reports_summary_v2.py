"""Read45original single-attempt sources and the already qualified cross-attempt0056 source.
No numerical oracle, target transport, model, task, rewrite or partial six-scope acceptance.
"""
from pathlib import Path
import collections,datetime,hashlib,json,sys,traceback
P=Path(__file__).resolve().parent.parent;SOURCE_ROOT=Path(__file__).resolve().parent;HERE=SOURCE_ROOT/'summary-schema-v2';HERE.mkdir(exist_ok=False)
FIVE=P/'priority-source-aware-transition'
OBS=FIVE/'five-scope-progress-20261030T230812831074.json'
OBS_SHA='3f8fd4f64d7fcfbefd1ed521ac3f724dcae13192fdef02611813f9b6f5b5a736'
def ref(p):
 p=Path(p).absolute();b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def write(p,d):
 with p.open('x') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
assert ref(OBS)['sha256']==OBS_SHA
assert ref(FIVE/'join_original_six_scope_reports.py')['sha256']=='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
assert not (HERE/'attempt-start.json').exists(),'Inspect the same source-check attempt, never overwrite it'
write(HERE/'attempt-start.json',dict(at=datetime.datetime.now().astimezone().isoformat(),entry=ref(__file__),observation=ref(OBS),numerical_oracle_called=False))
try:
 sys.path.insert(0,str(FIVE));import join_original_six_scope_reports as original
 base,data,pins,reference,unused_target_join=original.load_contract()
 from source_aware_five_reports import five_report_values
 observation=json.loads(OBS.read_bytes())
 assert not observation['active'] and not observation['failed'] and not observation['unresolved_attempts']
 assert observation['completed_five_scope_sequences']==46 and observation['five_scope_events']==7445
 rows=observation['completed'];expected=[x['sequence_id'] for x in data['rows']]
 original.require_ids(rows,expected)
 results=[];reports=[]
 for row in rows:
  context=original.sequence_context(base,data,reference,row['sequence_id'])
  receipt,values,report_refs,protocol=five_report_values(row,context,original)
  reports.append(dict(sequence_id=row['sequence_id'],receipt=row['receipt'],protocol=protocol))
  results.append(dict(sequence_id=row['sequence_id'],events=context['sequence']['expected_events'],source_task=context['sequence']['source_task'],original_archive=context['archive'],original_database=context['sequence']['database'],receipt=row['receipt'],original_five_reports=report_refs,numeric_counts={name:{key:value for key,value in r.items() if key in ['events','observations','rows','states','predictions','prefixes','component_decisions']} for name,r in values.items()},source_protocol=protocol,original_numeric_report_postconditions_called_unchanged=True,complete_six_scope=False))
 assert len(results)==46 and sum(r['events'] for r in results)==7445
 assert dict(collections.Counter(r['source_protocol'] for r in results))=={'unchanged_original_single_attempt_reader':45,'previously_qualified0056_cross_attempt_reader':1}
 counts=dict(collections.Counter(r['source_task'] for r in results));assert counts==pins['expected']['production_source_counts']
 assert sum(r['numeric_counts']['causal']['observations'] for r in results)==reference['reference_rows']==223355
 write(HERE/'full46-source-aware-five-scope-report-index.json',dict(kind='teacher3407_complete_source_aware_five_scope_index_v1',reports=reports,source_progress_observation=ref(OBS),source_check_entry=ref(__file__),semantic_ATOL_RTOL=[1e-8,1e-8],full46_six_scope_coverage=False,priority_training_admitted=False))
 result=dict(kind='teacher3407_full46_source_aware_five_report_source_gates_v1',at=datetime.datetime.now().astimezone().isoformat(),entry=ref(__file__),unchanged_original_five_report_helper=ref(FIVE/'join_original_six_scope_reports.py'),original_input_manifest=base['manifest'],source_progress_observation=ref(OBS),report_index=ref(HERE/'full46-source-aware-five-scope-report-index.json'),sequences=results,sequence_count=46,events=7445,causal_observation_rows=223355,production_source_counts=counts,source_aware_reader=ref(SOURCE_ROOT/'source_aware_five_reports.py'),prior_summary_only_schema_error=ref(SOURCE_ROOT/'failure.json'),same_attempt_original_five_report_function_calls=45,previously_qualified0056_strict_reader_calls=1,all_original_numeric_report_postconditions_retained=True,cross_attempt0056_explicitly_preserved=True,legacy_same_attempt_input_failure_preserved=ref(P/'full46-original-five-scope-completion-20261030/failure.json'),no_numerical_experiment_retried=True,all_original_report_headers_unchanged=True,source_archive_and_database_hashes_reused_from_original_execution_and_collector=True,large_database_rescan_not_claimed=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_recomputation_not_executed=True,numerical_oracle_or_model_executed=False,complete46_six_scope_numeric_coverage=False,original_complete45_target_transport_still_required=True,priority_training_admitted=False,full_A_K_complete=False)
 write(HERE/'full46-source-aware-five-scope-source-gates.json',result)
 print(json.dumps(dict(result=ref(HERE/'full46-source-aware-five-scope-source-gates.json'),five_scope_sequences=46,events=7445,full_six_scope=False,priority_training_admitted=False)))
except BaseException as e:
 write(HERE/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),numeric_execution=False,automatic_retry=False))
 raise
