"""One read-only post-hoc model diagnostic for a pre-recorded pure recovery. Not a recovery-off replay or physical-risk claim."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,math,sqlite3,time,traceback
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
C=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027'
DB=C/'complete-unit-0003/replay/sequence-0.sqlite'
DB_SHA='1e7d2e801eea9f68bf5f6edf6f127c765f2a563dc669a81c21e093be14c9f835'
ORACLE=B/'source-freezes/rbf-independent-action-capacity-undecided-v2-20261002/decoder_capacity.py'
ORACLE_SHA='2f05714726a48280f64bdb559a330e1fb3582cf33d58d51ffc7a7a2e82c3d6cc'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for b in iter(lambda:stream.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not __import__('sys').flags.optimize
 out=P/'same-state-action-once';assert not out.exists()
 structure=C/'independent/structure/result.json';assert sha(structure)=='3e5f0b5a1f71b6a2619b45f82b40f49f88386bc29fb5b82a2d64111e4c40210f'
 causal=C/'independent/causal/result.json';assert sha(causal)=='2c0de43149255bfdc8472a9da4bc03c7859c7028f8c9c8246c00224735a19bb4'
 factor=C/'independent/factors.json';assert sha(factor)=='38911daeacd8af4f8c475a3984a82be8fa5d0b259c1b4a1af3fddb9d3185986b'
 s=json.loads(structure.read_bytes());recoveries=s['result']['recoveries'];witness=next(r for r in recoveries if not r['merge_projection'] and not r['expired_output_only'] and not r['previously_discovered'])
 assert witness['event_ordinal']==2 and witness['previous_component']==witness['current_component']==83 and witness['output_handle']==989 and witness['predecessor_handle']==974
 assert sha(ORACLE)==ORACLE_SHA and sha(DB)==DB_SHA
 assert all(not Path(str(DB)+suffix).exists() for suffix in ['-wal','-shm','-journal'])
 spec=importlib.util.spec_from_file_location('frozen_recovery_conditional_decoder',ORACLE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);assert m.ATOL==m.RTOL==1e-8
 out.mkdir();binding={'at':datetime.datetime.now().astimezone().isoformat(),'database_sha256':DB_SHA,'structure_report_sha256':sha(structure),'causal_report_sha256':sha(causal),'factor_report_sha256':sha(factor),'action_oracle_sha256':ORACLE_SHA,'entry_sha256':sha(__file__),'fixed_witness':witness,'selection_rule':'first structurally reported non-merge, non-expired, previously-unexpanded recovery in this already supplied unit; post-hoc mechanism only','GT_read':False,'used_to_choose_model_or_budget':False,'official_test_posthoc_diagnostic':True,'automatic_retry':False}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro&immutable=1',uri=True);start=time.monotonic();cpu=time.process_time()
 try:
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};state=meta['config']['state']
  event_rows=[]
  for ordinal in [1,2]:
   prediction,audit=db.execute('SELECT prediction,audit FROM events WHERE ordinal=?',(ordinal,)).fetchone();event_rows.append((json.loads(prediction),json.loads(audit)))
  previous=next(r for r in event_rows[0][1]['components'] if r['component']==83);current=next(r for r in event_rows[1][1]['components'] if r['component']==83)
  prefix={h:(parent,depth,choice) for h,parent,depth,choice in db.execute('SELECT h,parent,depth,choice FROM pc83_prefixes')}
  n=current['nodes'];old_n=previous['nodes'];assert (old_n,n)==(36,51)
  slots=list(db.execute('SELECT source,frame FROM pc83_observations ORDER BY i'))[:n]
  support=[[] for _ in range(n)]
  for i,p in db.execute('SELECT i,p FROM pc83_potentials WHERE i<? ORDER BY i,p',(n,)):support[i].append(p)
  support=tuple(tuple(r) for r in support);slots=tuple(slots)
  chosen=m.path_from_prefixes(prefix,current['output_handle']);chosen_roots=m.legal_roots(chosen,support,slots)
  old_classes={m.legal_roots(m.path_from_prefixes(prefix,r['handle']),support[:old_n],slots[:old_n]) for r in previous['active']}
  old_classes.add(m.legal_roots(m.path_from_prefixes(prefix,previous['output_handle']),support[:old_n],slots[:old_n]))
  projected_roots=chosen_roots[:old_n];assert projected_roots not in old_classes
  ancestor=current['output_handle']
  while prefix[ancestor][1]>old_n:ancestor=prefix[ancestor][0]
  assert ancestor==witness['predecessor_handle']
  discovered=dict(db.execute('SELECT h,decision_us FROM pc83_discovered'))
  previous_decision=event_rows[0][0]['decision_timestamp_us'];assert ancestor not in discovered or discovered[ancestor]>previous_decision
  covering=[]
  for region in previous['frontier']:
   path=m.path_from_prefixes(prefix,region['handle']);roots=m.legal_roots(path,support[:old_n],slots[:old_n])
   excluded={m.legal_roots(m.path_from_prefixes(prefix,r['handle']),support[:old_n],slots[:old_n]) for r in region['excluded_leaves']}
   if projected_roots[:len(roots)]==roots and projected_roots not in excluded:covering.append(region['region_sha256'])
  assert covering==[witness['prior_residual_region_sha256']]
  active=tuple(m.path_from_prefixes(prefix,r['handle']) for r in current['active']);weights=tuple(r['log_weight'] for r in current['active']);indices=tuple(current['decision_indices'])
  budget=event_rows[1][1]['action_search_budget']-sum(r['decision']['action_search_steps'] for r in event_rows[1][1]['components'] if r['component']<83)
  frontier=state['paper_action_frontier'];assert budget==4096 and frontier==8192
  original_check=m.verify_in_capacity_summary(current,support,slots,prefix,budget,frontier,current['eta_upper'])
  actual=m.replay_search(support,slots,active,weights,indices,budget,frontier);assert actual['action']==chosen
  rows=[]
  for rec,path in zip(current['active'],active):
   roots=m.legal_roots(path,support,slots);rows.append({'handle':rec['handle'],'log_weight':rec['log_weight'],'projected_predecessor_was_retained_or_output':roots[:old_n] in old_classes,'path':path,'roots':roots})
  kept=[r for r in rows if r['projected_predecessor_was_retained_or_output']];removed=[r for r in rows if not r['projected_predecessor_was_retained_or_output']]
  assert kept and removed and any(r['handle']==current['output_handle'] for r in removed)
  # Same all-legal action domain and budgets; remove only conditional posterior classes unavailable under the recorded previous retained/output set.
  counter=m.replay_search(support,slots,tuple(r['path'] for r in kept),tuple(r['log_weight'] for r in kept),indices,budget,frontier)
  assert m.legal_roots(counter['action'],support,slots)==counter['roots']
  roots,probabilities,marginals,prior,bound=m.make_problem(support,slots,active,weights,indices)
  current_risk=bound(actual['roots']);counter_risk_under_same_actual_posterior=bound(counter['roots']);assert abs(current_risk-current['decision']['conditional_risk'])<=1e-8+1e-8*abs(current_risk)
  changed=[i for i in indices if actual['roots'][i]!=counter['roots'][i]]
  result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':meta['sequence_id'],'event_ordinal':2,'component':83,'old_nodes':old_n,'current_nodes':n,'unique_old_residual_region_verified':covering[0],'chosen_predecessor_unexpanded_at_previous_decision':True,'previous_retained_and_output_root_classes':len(old_classes),'active_handles':[r['handle'] for r in rows],'actual_retained_probabilities':dict(zip([str(r['handle']) for r in rows],probabilities)),'removed_posterior_handles':[r['handle'] for r in removed],'kept_posterior_handles':[r['handle'] for r in kept],'same_legal_support_slots_and_action_budget':True,'action_budget':budget,'frontier_limit':frontier,'original_recorded_decision_independently_reproduced':original_check,'actual_action':actual,'no_recovery_available_posterior_action':counter,'conditional_identity_root_decision_changed':bool(changed),'changed_root_indices':changed,'changed_root_fraction':len(changed)/len(indices),'actual_action_risk_under_original_conditional_posterior':current_risk,'counterfactual_action_risk_under_same_original_conditional_posterior':counter_risk_under_same_actual_posterior,'conditional_model_risk_difference':counter_risk_under_same_actual_posterior-current_risk,'eta_upper':current['eta_upper'],'actual_full_posterior_bound':current['decision']['risk_bound'],'bound_is_trivial_ceiling':current['decision']['risk_bound']==1.,'scope':'same-state posterior-availability ablation of one already recorded real component; not a full recovery-off replay, accuracy improvement or full posterior regret proof','GT_read':False,'parameters_or_budget_selected_from_this_case':False,'fresh_state_physical_outputs_independently_accepted':False,'whole_unit_fresh_state_pending':True,'prediction_quality_or_causal_identity_accuracy_accepted':False,'full_F_complete':False,'full_A_K_complete':False,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'automatic_retry':False}
  assert sha(DB)==DB_SHA and sha(ORACLE)==ORACLE_SHA and sha(structure)==binding['structure_report_sha256']
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
  print(json.dumps({k:result[k] for k in ['conditional_identity_root_decision_changed','changed_root_indices','actual_action_risk_under_original_conditional_posterior','counterfactual_action_risk_under_same_original_conditional_posterior','eta_upper','full_F_complete']}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
 finally:db.close()
if __name__=='__main__':main()
