"""Independently recompute recorded and conditional-counterfactual component outputs from original causal observations. No GT, fitting, production or retry."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,os,sqlite3,sys,time,traceback
import numpy as np
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
DB=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027/complete-unit-0003/replay/sequence-0.sqlite'
DB_SHA='1e7d2e801eea9f68bf5f6edf6f127c765f2a563dc669a81c21e093be14c9f835'
ORACLE=B/'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py'
ORACLE_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
ACTION_RESULT=P/'same-state-action-once/result.json'
ACTION_SHA='16fedb8d46b863a179d44ae19cd24b96d6841391317c80a3b56b55694c0c0490'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def close_record(left,right):
 assert left['track_id']==right['track_id'] and left['class_label']==right['class_label']
 maximum=0.
 for key in ['mean','covariance','score']:
  a,b=np.asarray(left[key]),np.asarray(right[key]);assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all();np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8);maximum=max(maximum,float(np.max(np.abs(a-b))))
 return maximum
def main():
 assert not sys.flags.optimize
 for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(key)=='1'
 assert sha(ACTION_RESULT)==ACTION_SHA and sha(ORACLE)==ORACLE_SHA and sha(DB)==DB_SHA
 previous=json.loads(ACTION_RESULT.read_bytes());assert previous['same_legal_support_slots_and_action_budget'] and previous['original_recorded_decision_independently_reproduced']['complete']
 out=P/'same-state-outputs-once';assert not out.exists();out.mkdir()
 binding={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'database_sha256':DB_SHA,'action_result_sha256':ACTION_SHA,'frozen_state_oracle_sha256':ORACLE_SHA,'atol':1e-8,'rtol':1e-8,'original_causal_observations_recomputed':True,'GT_read':False,'official_test_posthoc_diagnostic':True,'automatic_retry':False}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');db=sqlite3.connect(DB.resolve().as_uri()+'?mode=ro&immutable=1',uri=True);start=time.monotonic();cpu=time.process_time()
 try:
  m=load('independent_same_state_output_oracle',ORACLE);assert m.ATOL==m.RTOL==1e-8
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};prediction,audit=map(json.loads,db.execute('SELECT prediction,audit FROM events WHERE ordinal=2').fetchone());summary=next(r for r in audit['components'] if r['component']==83)
  prefix={h:(parent,depth,choice) for h,parent,depth,choice in db.execute('SELECT h,parent,depth,choice FROM pc83_prefixes')}
  action_source=B/'source-freezes/rbf-independent-action-capacity-undecided-v2-20261002/decoder_capacity.py';assert sha(action_source)=='2f05714726a48280f64bdb559a330e1fb3582cf33d58d51ffc7a7a2e82c3d6cc';action=load('independent_same_state_action_path',action_source)
  target=tuple(previous['no_recovery_available_posterior_action']['action']);matches=[r['handle'] for r in summary['active'] if action.path_from_prefixes(prefix,r['handle'])==target];assert len(matches)==1
  current_handle=summary['output_handle'];counter_handle=matches[0];k=m.Kernel(db,83)
  args=(prediction['box_reference_timestamp_us'],meta['config']['state'],meta['sequence_id'],prediction['decision_timestamp_us'])
  actual=k.outputs(current_handle,*args);counter=k.outputs(counter_handle,*args)
  actual_map={r['track_id']:r for r in actual};counter_map={r['track_id']:r for r in counter};production={r['track_id']:r for r in prediction['predictions']};assert len(actual_map)==len(actual)>0 and len(counter_map)==len(counter)
  assert actual_map.keys()<=production.keys();maximum=max(close_record(row,production[identifier]) for identifier,row in actual_map.items())
  removed=sorted(actual_map.keys()-counter_map.keys());added=sorted(counter_map.keys()-actual_map.keys());shared=sorted(actual_map.keys()&counter_map.keys());changed=[];within=[];deltas=[]
  for identifier in shared:
   a,b=actual_map[identifier],counter_map[identifier];assert a['class_label']==b['class_label']
   differences={key:float(np.max(np.abs(np.asarray(a[key])-np.asarray(b[key])))) for key in ['mean','covariance','score']}
   same=all(np.allclose(a[key],b[key],atol=1e-8,rtol=1e-8) for key in ['mean','covariance','score'])
   (within if same else changed).append(identifier);deltas.append({'track_id':identifier,'max_abs_differences':differences,'within_original_tolerance':same})
  event_counter=[r for identifier,r in production.items() if identifier not in actual_map]+counter;assert len({r['track_id'] for r in event_counter})==len(event_counter)
  def serial(rows):
   return [{key:(value.tolist() if isinstance(value,np.ndarray) else value) for key,value in row.items()} for row in rows]
  (out/'actual-component-outputs.json').write_text(json.dumps(serial(actual),indent=2,allow_nan=False)+'\n');(out/'counterfactual-component-outputs.json').write_text(json.dumps(serial(counter),indent=2,allow_nan=False)+'\n')
  result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':meta['sequence_id'],'event_ordinal':2,'component':83,'actual_handle':current_handle,'counterfactual_handle':counter_handle,'actual_component_outputs':len(actual),'counterfactual_component_outputs':len(counter),'actual_global_outputs':len(production),'counterfactual_global_output_count_with_other_components_held_fixed':len(event_counter),'recorded_actual_component_output_states_scores_and_IDs_independently_matched':True,'maximum_absolute_actual_output_error':maximum,'ATOL':1e-8,'RTOL':1e-8,'track_IDs_removed_without_recovered_posterior_class':removed,'track_IDs_added_without_recovered_posterior_class':added,'shared_track_IDs_with_values_changed_above_original_tolerance':changed,'shared_track_IDs_with_values_within_original_tolerance':within,'shared_track_differences':deltas,'current_emitted_output_changed_under_conditional_posterior_ablation':bool(removed or added or changed),'GT_read':False,'future_observations_used':False,'no_recovery_full_replay_executed':False,'whole_unit_or_cohort_state_acceptance':False,'causal_physical_accuracy_improvement_proven':False,'eta_upper':previous['eta_upper'],'formal_full_posterior_regret_or_bound_improvement':False,'parameter_or_budget_selection_from_official_test':False,'full_F_complete':False,'full_A_K_complete':False,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'automatic_retry':False}
  assert sha(DB)==DB_SHA and sha(ORACLE)==ORACLE_SHA and sha(ACTION_RESULT)==ACTION_SHA
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({key:result[key] for key in ['actual_component_outputs','counterfactual_component_outputs','actual_global_outputs','counterfactual_global_output_count_with_other_components_held_fixed','maximum_absolute_actual_output_error','current_emitted_output_changed_under_conditional_posterior_ablation','full_F_complete']}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
 finally:db.close()
if __name__=='__main__':main()
