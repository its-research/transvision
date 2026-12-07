"""Two recorded merge-projection decision diagnostics, preserving all source/support/budget gates. Post-hoc, not pure recovery or a complete ablation."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,os,sqlite3,sys,time,traceback
import numpy as np
P=Path(__file__).resolve().parent;B=Path('/Volumes/Data/test/recover-before-fuse')
C=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027'
DB=C/'complete-unit-0003/replay/sequence-0.sqlite';DB_SHA='1e7d2e801eea9f68bf5f6edf6f127c765f2a563dc669a81c21e093be14c9f835'
ACTION=B/'source-freezes/rbf-independent-action-capacity-undecided-v2-20261002/decoder_capacity.py';ACTION_SHA='2f05714726a48280f64bdb559a330e1fb3582cf33d58d51ffc7a7a2e82c3d6cc'
STATE=B/'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py';STATE_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def material(db,component,n):
 assert type(component) is int and component>0 and type(n) is int and n>0
 prefix={h:(p,d,c) for h,p,d,c in db.execute(f'SELECT h,parent,depth,choice FROM pc{component}_prefixes')}
 raw=[json.loads(value) for value, in db.execute(f'SELECT raw FROM pc{component}_observations WHERE i<? ORDER BY i',(n,))]
 slots=list(db.execute(f'SELECT source,frame FROM pc{component}_observations WHERE i<? ORDER BY i',(n,)));support=[[] for _ in range(n)]
 assert len(raw)==len(slots)==n
 for i,p in db.execute(f'SELECT i,p FROM pc{component}_potentials WHERE i<? ORDER BY i,p',(n,)):support[i].append(p)
 return {'prefix':prefix,'rows':raw,'ids':[r['node']['node_id'] for r in raw],'slots':tuple(slots),'support':tuple(tuple(row) for row in support)}
def main():
 assert not sys.flags.optimize
 for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(key)=='1'
 report=C/'independent/structure/result.json';assert sha(report)=='3e5f0b5a1f71b6a2619b45f82b40f49f88386bc29fb5b82a2d64111e4c40210f'
 assert sha(ACTION)==ACTION_SHA and sha(STATE)==STATE_SHA and sha(DB)==DB_SHA
 previous=json.loads(report.read_bytes());records=[r for r in previous['result']['recoveries'] if r['merge_projection']];assert len(records)==4 and {(r['event_ordinal'],r['current_component']) for r in records}=={(3,107),(4,113)}
 out=P/'remaining-merge-decisions-once';assert not out.exists();out.mkdir();binding={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'database_sha256':DB_SHA,'structure_report_sha256':sha(report),'action_oracle_sha256':ACTION_SHA,'state_oracle_sha256':STATE_SHA,'predeclared_scope':'all four remaining predecessor recovery records grouped into two distinct merged component decisions','GT_read':False,'test_case_used_to_tune_model_or_budget':False,'automatic_retry':False};(out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
 db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro&immutable=1',uri=True);started=time.monotonic();cpu=time.process_time()
 try:
  a=load('frozen_merge_action_decoder',ACTION);f=load('frozen_merge_fresh_state',STATE);meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};state=meta['config']['state'];results=[]
  for ordinal,component in [(3,107),(4,113)]:
   pred,audit=map(json.loads,db.execute('SELECT prediction,audit FROM events WHERE ordinal=?',(ordinal,)).fetchone());old_pred,old_audit=map(json.loads,db.execute('SELECT prediction,audit FROM events WHERE ordinal=?',(ordinal-1,)).fetchone());current=next(v for v in audit['components'] if v['component']==component);n=current['nodes'];assert n<=meta['config']['max_decision_nodes']
   data=material(db,component,n);prefix=data['prefix'];support=data['support'];slots=data['slots'];local={v:i for i,v in enumerate(data['ids'])};assert len(local)==n
   parents=[r for r in records if (r['event_ordinal'],r['current_component'])==(ordinal,component)];parent_data={};coverings=[]
   for witness in parents:
    old=next(v for v in old_audit['components'] if v['component']==witness['previous_component']);old_data=material(db,witness['previous_component'],old['nodes']);old_data['summary']=old;old_data['by_id']={v:i for i,v in enumerate(old_data['ids'])};assert set(old_data['ids'])<=set(local)
    old_data['classes']={a.legal_roots(a.path_from_prefixes(old_data['prefix'],r['handle']),old_data['support'],old_data['slots']) for r in old['active']}
    old_data['classes'].add(a.legal_roots(a.path_from_prefixes(old_data['prefix'],old['output_handle']),old_data['support'],old_data['slots']));parent_data[witness['previous_component']]=old_data
   def project(path,old_data):
    choices=[]
    for node in old_data['ids']:
     current_index=local[node];p=path[current_index]
     if p==-1:choices.append(-1)
     elif data['ids'][p] in old_data['by_id']:choices.append(old_data['by_id'][data['ids'][p]])
     else:return None,None
    choices=tuple(choices)
    if any(p not in old_data['support'][i] for i,p in enumerate(choices)):return None,None
    return choices,a.legal_roots(choices,old_data['support'],old_data['slots'])
   chosen=a.path_from_prefixes(prefix,current['output_handle'])
   for witness in parents:
    old_data=parent_data[witness['previous_component']];choices,roots=project(chosen,old_data);assert roots is not None and roots not in old_data['classes']
    record=next(v for v in current['recovery_events'] if v['previous_component']==witness['previous_component'])
    projection_sha=hashlib.sha256(canonical(['root_partition_predecessor_projection_v1',witness['previous_component'],list(choices)])).hexdigest();assert projection_sha==record['projection_sha256']
    regions=[]
    for region in old_data['summary']['frontier']:
     path=a.path_from_prefixes(old_data['prefix'],region['handle']);region_roots=a.legal_roots(path,old_data['support'],old_data['slots'])
     exclusions={a.legal_roots(a.path_from_prefixes(old_data['prefix'],r['handle']),old_data['support'],old_data['slots']) for r in region['excluded_leaves']}
     if roots[:len(region_roots)]==region_roots and roots not in exclusions:regions.append(region['region_sha256'])
    assert regions==[witness['prior_residual_region_sha256']];coverings.append({'predecessor_component':witness['previous_component'],'projection_sha256':projection_sha,'unique_prior_residual_region_sha256':regions[0]})
   active=tuple(a.path_from_prefixes(prefix,r['handle']) for r in current['active']);weights=tuple(r['log_weight'] for r in current['active']);indices=tuple(current['decision_indices']);budget=audit['action_search_budget']-sum(r['decision']['action_search_steps'] for r in audit['components'] if r['component']<component);frontier=state['paper_action_frontier'];assert budget>=0 and frontier==8192
   checked=a.verify_in_capacity_summary(current,support,slots,prefix,budget,frontier,current['eta_upper']);actual=a.replay_search(support,slots,active,weights,indices,budget,frontier);assert actual['action']==chosen
   kept=[];removed=[]
   for index,path in enumerate(active):
    available=all(project(path,old_data)[1] in old_data['classes'] for old_data in parent_data.values())
    (kept if available else removed).append(index)
   case={'event_ordinal':ordinal,'component':component,'nodes':n,'merge_projection':True,'predecessor_records':coverings,'original_all_legal_action_reproduced':checked,'action_budget':budget,'frontier_limit':frontier,'active_handles':[r['handle'] for r in current['active']],'removed_posterior_handles':[current['active'][i]['handle'] for i in removed],'kept_posterior_handles':[current['active'][i]['handle'] for i in kept],'eta_upper':current['eta_upper'],'full_posterior_bound':current['decision']['risk_bound'],'not_a_pure_recovery_witness':True,'not_a_recovery_off_full_replay':True}
   if not kept:
    case.update(counterfactual_status='no_previous-class-available conditional posterior; no optimum or output effect claimed',qualifying_visible_pure_recovery_advantage=False);results.append(case);continue
   counter=a.replay_search(support,slots,tuple(active[i] for i in kept),tuple(weights[i] for i in kept),indices,budget,frontier)
   matches=[current['active'][i]['handle'] for i in kept if active[i]==counter['action']];assert len(matches)==1
   k=f.Kernel(db,component);args=(pred['box_reference_timestamp_us'],state,meta['sequence_id'],pred['decision_timestamp_us']);emitted=k.outputs(current['output_handle'],*args);other=k.outputs(matches[0],*args);actual_map={r['track_id']:r for r in emitted};other_map={r['track_id']:r for r in other};production={r['track_id']:r for r in pred['predictions']};assert actual_map.keys()<=production.keys();max_error=0.
   for identifier,row in actual_map.items():
    assert row['class_label']==production[identifier]['class_label']
    for key in ['mean','covariance','score']:
     np.testing.assert_allclose(row[key],production[identifier][key],atol=1e-8,rtol=1e-8);max_error=max(max_error,float(np.max(np.abs(np.asarray(row[key])-np.asarray(production[identifier][key])))))
   removed_ids=sorted(actual_map.keys()-other_map.keys());added_ids=sorted(other_map.keys()-actual_map.keys());changed_values=[]
   for identifier in sorted(actual_map.keys()&other_map.keys()):
    left,right=actual_map[identifier],other_map[identifier]
    if left['class_label']!=right['class_label'] or any(not np.allclose(left[key],right[key],atol=1e-8,rtol=1e-8) for key in ['mean','covariance','score']):changed_values.append(identifier)
   _,_,_,_,bound=a.make_problem(support,slots,active,weights,indices);changed=[i for i in indices if actual['roots'][i]!=counter['roots'][i]]
   def serial(rows):return [{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in row.items()} for row in rows]
   case.update(counterfactual_status='evaluated with unchanged all-legal domain/budget',counterfactual_handle=matches[0],changed_root_indices=changed,actual_risk_same_conditional_posterior=bound(actual['roots']),counter_action_risk_same_conditional_posterior=bound(counter['roots']),actual_outputs=len(emitted),counterfactual_outputs=len(other),actual_output_max_abs_error=max_error,removed_track_ids=removed_ids,added_track_ids=added_ids,shared_ids_with_values_changed_above_original_tolerance=changed_values,current_emitted_output_changed=bool(removed_ids or added_ids or changed_values),actual_component_outputs=serial(emitted),counterfactual_component_outputs=serial(other),actual_action=actual,counter_action=counter,qualifying_visible_pure_recovery_advantage=False)
   results.append(case)
  assert len(results)==2 and sum(len(r['predecessor_records']) for r in results)==4
  assert sha(DB)==DB_SHA and sha(ACTION)==ACTION_SHA and sha(STATE)==STATE_SHA and sha(report)==binding['structure_report_sha256']
  result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':meta['sequence_id'],'two_distinct_merged_decisions':results,'predecessor_recovery_records':4,'current_decisions':2,'same_state_posterior_availability_diagnostic_only':True,'pure_nonmerge_recovery_benefit_claimed':False,'GT_read':False,'model_or_budget_selected_from_test':False,'full_F_complete':False,'whole_unit_or_cohort_accepted':False,'teacher_or_production_modified':False,'wall_seconds':time.monotonic()-started,'CPU_seconds':time.process_time()-cpu,'automatic_retry':False}
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'merge_decisions':2,'cases':[{k:r[k] for k in ['event_ordinal','component','counterfactual_status','actual_outputs','counterfactual_outputs','current_emitted_output_changed'] if k in r} for r in results],'full_F_complete':False}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
 finally:db.close()
if __name__=='__main__':main()
