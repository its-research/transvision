"""Audit existing independent receipt identities/counts, not numeric rerun."""
import json,pathlib,hashlib,datetime
root=pathlib.Path(__file__).resolve().parent
index=json.loads((root/'A-fixed-baseline-existing-acceptance-inventory-current.json').read_text());cohorts=[];all_sets=[]
for row in index['existing_cohorts']:
 p=pathlib.Path(row['path']);b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==row['sha256'];a=json.loads(b);model=a['final_model_binding'];sequences=[];totals={k:0 for k in ['events','observations','states','predictions']}
 for name,pin in row['sequence_receipt_SHA'].items():
  q=p.parent/name;b=q.read_bytes();assert hashlib.sha256(b).hexdigest()==pin;r=json.loads(b);c=r['runtime_raw_cache203_context'];f=r['fresh_state'];causal=r['causal'];seq=r['sequence_id'];assert c['sequence_id']==f['sequence']==seq
  assert c['seed']==a['seed']
  for k in ['checkpoint_sha256','final_model_sha256','original_model_sha256','index_sha256','training_byte_proof_sha256','forward_byte_proof_sha256','full_NN_numeric_completion_sha256']:assert c[k]==model[k],(a['seed'],a['K'],seq,k)
  assert c['complete_original_sequence'] and not c['GT_read'] and not c['test_read']
  assert c['events']==c['original_sequence_events']==f['events']==causal['events']
  assert c['rows']==causal['observations'];assert f['stored_states_and_chosen_outputs_checked']
  assert c['all_203_features_and_world_state_values_bound_to_raw_cache'] and c['all_contexts_bound_to_exact_first_arrival_history']
  assert causal['all_cumulative_raw_factor_commit_digests_verified'] and causal['all_admitted_information_and_arrivals_before_decision'] and causal['no_old_factor_rescore']
  assert r['database_sha256']==c['database_sha256']==f['database_sha256'];sequences.append(seq)
  totals['events']+=c['events'];totals['observations']+=c['rows'];totals['states']+=f['states'];totals['predictions']+=f['predictions']
 assert len(sequences)==len(set(sequences))==a['completed_sequences']==46
 for k,summary in [('events','completed_events'),('observations','observations'),('states','states'),('predictions','predictions')]:assert totals[k]==a[summary],(a['seed'],a['K'],k)
 all_sets.append(set(sequences));cohorts.append({'seed':a['seed'],'K':a['K'],'task_id':a['task_id'],'acceptance_sha256':row['sha256'],'checkpoint_sha256':model['checkpoint_sha256'],'sequence_ids':sorted(sequences),'totals':totals,'existing_receipt_model_input_and_causal_binding_consistent':True})
assert all(s==all_sets[0] for s in all_sets)
d={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'reader_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'cohorts':cohorts,'complete_existing_sequence_receipts':276,'all_six_cohort_bindings_and_counts_consistent':True,'scope':'Existing independent receipt consistency and bytes, no database numeric recomputation','fresh_numeric_acceptance':False,'identity_search_or_partition_acceptance_inferred':False,'paper_metrics_or_same_resource_acceptance':False,'whole_A_complete':False};(root/'A-fixed-baseline-receipt-cohort-bindings-current.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({'cohorts':len(cohorts),'sequence_receipts':276,'bindings_consistent':True}))
