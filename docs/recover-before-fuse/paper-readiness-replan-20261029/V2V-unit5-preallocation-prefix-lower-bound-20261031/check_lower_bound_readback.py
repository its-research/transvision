"""Independent terminal-snapshot integer check; never call the original event."""
from pathlib import Path
from functools import reduce
import ast,copy,datetime,hashlib,json,tarfile
P=Path(__file__).resolve().parent
def ref(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):assert ref(Path(pin['path']))==pin;return json.loads(Path(pin['path']).read_bytes())
def verify(x):
 assert x['kind']=='conditional_existing_single272_preallocation_prefix_capacity_floor_v1'
 original=read(x['readback']);contract=read(x['contract']);assert contract['event_ordinal']==272
 pin=original['registered_artifacts']['single-transaction-diagnostic'];a=Path(pin['path']);assert ref(a)==x['registered_archive'] and ref(a)['sha256']==pin['sha256']
 with tarfile.open(a) as tar:
  raw=tar.extractfile('output/terminal.json').read();terminal=json.loads(raw)
 assert hashlib.sha256(raw).hexdigest()==x['raw_terminal_SHA'] and terminal==original['terminal'];assert terminal['event_ordinal']==272 and terminal['event_id']==contract['event']['event_id']
 snap=terminal['observed_capacity']['storage_guard_exceptions'][0]['snapshot'];rows=snap['components'];by_id={r['component']:r for r in rows};assert len(rows)==len(by_id)
 live=[by_id[k] for k in sorted(by_id) if by_id[k]['live']];arch=[by_id[k] for k in sorted(by_id) if not by_id[k]['live']]
 assert live==x['live_components'] and arch==x['archived_components'] and len(live)==x['live_count']==38 and len(arch)==x['archived_count']==221
 assert all(v['prefix_rows']-v['member_rows']==1 for v in live)
 A=reduce(lambda total,v:total+v['prefix_rows'],arch,0);N=reduce(lambda total,v:total+v['member_rows'],live,0);floor=A+N+len(live);observed=reduce(lambda total,v:total+v['prefix_rows'],rows,0);chain=reduce(lambda total,v:total+v['member_rows']+1,rows,0);archive_chain=reduce(lambda total,v:total+v['member_rows']+1,arch,0)
 assert (A,N,floor,observed,chain,A-archive_chain)==(970394,34748,1005180,1005180,910602,94578)
 expected={'archived_prefix_records':A,'live_member_rows':N,'live_root_records':len(live),'minimum_prefix_records_with_archived_rows_fixed':floor,'observed_total_prefix_records':observed,'original_prefix_record_limit':snap['prefix_limit'],'mandatory_floor_excess':floor-snap['prefix_limit'],'all_namespace_single_chain_baseline':chain,'historical_prefix_surplus_over_single_chain_baseline':A-archive_chain}
 for key,value in expected.items():assert x[key]==value
 assert snap['prefix_limit']==1000000 and snap['frontier_limit']==65536 and snap['all_live_kernels_loaded'] and snap['all_prefix_tables_present'] and snap['in_transaction']
 assert x['every_live_component_at_its_single_complete_chain_row_minimum'] and x['guard_before_first_allocation_work'] and x['all_namespace_baseline_is_not_a_pruning_proof']
 for key in ['lowering_current_search_work_or_GPU_batch_repairs_this_fixed_snapshot','earlier_trajectory_or_new_lossless_representation_feasibility_proven','archived_rows_may_be_discarded_or_unbilled','new_budget_authorized','model_dataset_or_new_metric_executed','live_tasks_modified','original_sources_or_data_modified','numerical_tolerances_changed','full_unit5_or_F_G_H_I_or_A_K_accepted']:assert x[key] is False
 assert x['new_failed_event_replay_calls']==0
 files={Path(p['path']).name:Path(p['path']) for p in x['actual_runtime_sources']}
 for pin in x['actual_runtime_sources']:
  assert ref(Path(pin['path']))==pin;key='transvision/models/event_track_v2x/'+Path(pin['path']).name;assert pin['sha256']==contract['runtime_sources'][key]['sha256']
 for a in x['source_anchors']:
  source=Path(a['file']).read_text();nodes=[v for v in ast.walk(ast.parse(source)) if isinstance(v,ast.FunctionDef) and v.name==a['method']];assert len(nodes)==1;v=nodes[0];assert (v.lineno,v.end_lineno)==(a['first_line'],a['last_line']) and hashlib.sha256(ast.get_source_segment(source,v).encode()).hexdigest()==a['source_segment_SHA']
 inf=next(v for v in ast.walk(ast.parse(files['persistent_component_tracking.py'].read_text())) if isinstance(v,ast.FunctionDef) and v.name=='_component_inference')
 calls=[v for v in ast.walk(inf) if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute)];order=dict(seed_last_line=max(v.lineno for v in calls if v.func.attr=='seed_complete_action'),first_shared_guard_line=min(v.lineno for v in calls if v.func.attr=='_storage_counts'),first_allocation_work_line=min(v.lineno for v in calls if v.func.attr=='_next_allocation_work'))
 assert order==x['source_order'] and order['seed_last_line']<order['first_shared_guard_line']<order['first_allocation_work_line']
 return expected

def main():
 path=P/'structural-lower-bound.json';x=json.loads(path.read_text());result=verify(x);checks=['raw terminal259components and actual frozen source floor independently verified']
 mutations=[('wrong_floor',lambda r:r.update(minimum_prefix_records_with_archived_rows_fixed=999999)),('higher_cap',lambda r:r.update(original_prefix_record_limit=2000000)),('drop_archived_cost',lambda r:r.update(archived_prefix_records=0)),('changed_live_rows',lambda r:r['live_components'][0].update(prefix_rows=0)),('wrong_excess',lambda r:r.update(mandatory_floor_excess=0)),('claim_pruning_proven',lambda r:r.update(all_namespace_baseline_is_not_a_pruning_proof=False)),('claim_fix_feasible',lambda r:r.update(earlier_trajectory_or_new_lossless_representation_feasibility_proven=True)),('unbilled_archive',lambda r:r.update(archived_rows_may_be_discarded_or_unbilled=True)),('claim_full_unit',lambda r:r.update(full_unit5_or_F_G_H_I_or_A_K_accepted=True)),('wrong_guard_order',lambda r:r['source_order'].update(first_shared_guard_line=9999))]
 for name,mutate in mutations:
  v=copy.deepcopy(x);mutate(v)
  try:verify(v)
  except (AssertionError,KeyError):checks.append(name+' rejected')
  else:raise AssertionError('invalid bound admitted '+name)
 out=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='independent_existing_snapshot_integer_floor_readback_v1',report=ref(path),entry=ref(Path(__file__)),integer_results=result,checks=checks,passed=len(checks),new_failed_event_calls=0,conditional_on_fixed_archive_partition_and_fallback_representation=True,original_warm_history_not_reexecuted=True,feasible_new_representation_or_earlier_trajectory_not_proven=True,full_unit5_or_A_K_accepted=False)
 with (P/'independent-readback.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(dict(proof=str(P/'independent-readback.json'),passed=len(checks),floor=result['minimum_prefix_records_with_archived_rows_fixed'],cap=result['original_prefix_record_limit'],new_event_calls=0)))
if __name__=='__main__':main()
