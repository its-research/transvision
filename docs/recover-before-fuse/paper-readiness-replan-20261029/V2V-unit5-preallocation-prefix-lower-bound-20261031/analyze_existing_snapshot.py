"""Conditional structural capacity floor from existing frozen failure bytes only."""
from pathlib import Path,PurePosixPath
import ast,datetime,hashlib,json,tarfile,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
READBACK=Path('/Volumes/Data/test/recover-before-fuse/V2V-unit5-single272-diagnostic-collection-20261030T1651/all-registered-and-single-transaction-readback.json')
READBACK_SHA='3b926360382b5b94a4e05d9c093017707bee6212510723981aa3402a883fb325'
CONTRACT=ROOT/'docs/recover-before-fuse/V2V-state-before-filter-optimization-20261027/unit5-qualified-overlay-preparation/four-card-route/failed-transaction-observer-20261029/single-event-contract.json'
def ref(p):
 b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def method(p,name):
 source=p.read_text();nodes=[n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==name];assert len(nodes)==1;node=nodes[0];return node,ast.get_source_segment(source,node)
def main():
 began=time.monotonic();cpu=time.process_time();assert not (HERE/'structural-lower-bound.json').exists()
 assert ref(READBACK)['sha256']==READBACK_SHA and ref(CONTRACT)['sha256']=='6d291580a32f844e50ae7fc2afbb8ee3eb3f9d1bd320559c3cbce834bc847c90'
 r=json.loads(READBACK.read_text());c=json.loads(CONTRACT.read_text());assert r['complete_diagnostic'] and r['diagnostic_outcome']=='expected_capacity_exception_observed' and not r['independent_numeric_accepted']
 artifact=r['registered_artifacts']['single-transaction-diagnostic'];a=Path(artifact['path']);assert ref(a)['sha256']==artifact['sha256'] and a.stat().st_size==artifact['bytes'];members={}
 with tarfile.open(a) as tar:
  for m in tar:
   q=PurePosixPath(m.name);assert m.isfile() and not q.is_absolute() and '..' not in q.parts and m.name not in members and m.size<4*1024**2
   b=tar.extractfile(m).read();assert len(b)==m.size;members[m.name]=b
 term=json.loads(members['output/terminal.json']);assert term==r['terminal'];trace=[json.loads(x) for x in members['output/capacity-trace.jsonl'].splitlines()];exceptions=[x for x in trace if x.get('phase')=='_storage_counts:exception'];assert len(exceptions)==1
 raw=exceptions[0];snap=raw['snapshot'];assert snap==r['measured_capacity']['storage_guard_exceptions'][0]['snapshot']
 assert [x['ordinal'] for x in trace]==list(range(len(trace)))
 assert term['event_ordinal']==c['event_ordinal']==272 and raw['event_id']==term['event_id']==c['event']['event_id']
 assert snap['in_transaction'] and snap['all_live_kernels_loaded'] and snap['all_prefix_tables_present'] and snap['prefix_over_limit'] and not snap['frontier_over_limit']
 rows=snap['components'];assert len({x['component'] for x in rows})==len(rows)
 for x in rows:
  assert type(x['component']) is int and x['component']>0 and type(x['live']) is bool
  assert type(x['member_rows']) is int and x['member_rows']>=0 and type(x['prefix_rows']) is int and x['prefix_rows']>=1
 live=[x for x in rows if x['live']];archived=[x for x in rows if not x['live']];assert len(live)==38 and len(archived)==221
 assert all(x['prefix_rows']==x['member_rows']+1 for x in live)
 archive_prefixes=sum(x['prefix_rows'] for x in archived);live_members=sum(x['member_rows'] for x in live);live_roots=len(live);minimum=archive_prefixes+live_members+live_roots;observed=sum(x['prefix_rows'] for x in rows)
 assert minimum==observed==snap['total_prefix_rows']==1005180 and snap['prefix_limit']==1000000 and snap['frontier_limit']==65536
 all_chains=sum(x['member_rows']+1 for x in rows);archive_chain_min=sum(x['member_rows']+1 for x in archived);historical_surplus=archive_prefixes-archive_chain_min
 # Bind exact actual runtime sources. The working-tree forest differs at_predict; use its actual frozen overlay.
 files={name:ROOT/('transvision/models/event_track_v2x/'+name) for name in ['persistent_component_tracking.py','persistent_component_store.py']}
 files['persistent_forest.py']=ROOT/'docs/recover-before-fuse/V2V-state-before-filter-optimization-20261027/full-unit4-retry-preparation/local-overlay-source-check-v1/runtime/transvision/models/event_track_v2x/persistent_forest.py'
 pins=[]
 for name,f in files.items():
  pin=ref(f);expected=c['runtime_sources']['transvision/models/event_track_v2x/'+name];assert pin['sha256']==expected['sha256'] and pin['bytes']==expected['bytes'];pins.append(pin)
 inference,inf=method(files['persistent_component_tracking.py'],'_component_inference');counts,cnt=method(files['persistent_component_tracking.py'],'_storage_counts');activate,act=method(files['persistent_component_store.py'],'activate_kernel');child,ch=method(files['persistent_forest.py'],'_child');create,cr=method(files['persistent_component_store.py'],'create_kernel')
 first_guard=min(n.lineno for n in ast.walk(inference) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_storage_counts');seed_last=max(n.lineno for n in ast.walk(inference) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='seed_complete_action');allocation_first=min(n.lineno for n in ast.walk(inference) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_next_allocation_work')
 assert seed_last<first_guard<allocation_first and 'SELECT component FROM component_catalog' in cnt and 'parent.depth + 1' in ch and 'INSERT INTO prefixes(parent,depth' in ch
 assert 'for choice in fallback_parents:' in act and 'len(fallback_parents) != count' in act and 'INSERT INTO prefixes VALUES(0,NULL,0' in cr
 anchors=[dict(file=str(files[file]),method=name,first_line=node.lineno,last_line=node.end_lineno,source_segment_SHA=hashlib.sha256(segment.encode()).hexdigest()) for file,name,node,segment in [('persistent_component_tracking.py','_storage_counts',counts,cnt),('persistent_component_tracking.py','_component_inference',inference,inf),('persistent_component_store.py','activate_kernel',activate,act),('persistent_component_store.py','create_kernel',create,cr),('persistent_forest.py','_child',child,ch)]]
 out=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='conditional_existing_single272_preallocation_prefix_capacity_floor_v1',readback=ref(READBACK),contract=ref(CONTRACT),registered_archive=ref(a),raw_terminal_SHA=hashlib.sha256(members['output/terminal.json']).hexdigest(),raw_trace_SHA=hashlib.sha256(members['output/capacity-trace.jsonl']).hexdigest(),actual_runtime_sources=pins,source_anchors=anchors,live_components=live,archived_components=archived,live_count=len(live),archived_count=len(archived),archived_prefix_records=archive_prefixes,live_member_rows=live_members,live_root_records=live_roots,minimum_prefix_records_with_archived_rows_fixed=minimum,observed_total_prefix_records=observed,original_prefix_record_limit=snap['prefix_limit'],mandatory_floor_excess=minimum-snap['prefix_limit'],every_live_component_at_its_single_complete_chain_row_minimum=True,guard_before_first_allocation_work=True,source_order=dict(seed_last_line=seed_last,first_shared_guard_line=first_guard,first_allocation_work_line=allocation_first),historical_prefix_surplus_over_single_chain_baseline=historical_surplus,all_namespace_single_chain_baseline=all_chains,all_namespace_baseline_is_not_a_pruning_proof=True,conditional_scope='Qualified cold-cache single-event diagnostic snapshot only; archived records, membership partition and complete fallback-path materialization fixed; not all possible earlier trajectories or algorithms',lowering_current_search_work_or_GPU_batch_repairs_this_fixed_snapshot=False,earlier_trajectory_or_new_lossless_representation_feasibility_proven=False,archived_rows_may_be_discarded_or_unbilled=False,new_budget_authorized=False,new_failed_event_replay_calls=0,model_dataset_or_new_metric_executed=False,live_tasks_modified=False,original_sources_or_data_modified=False,numerical_tolerances_changed=False,full_unit5_or_F_G_H_I_or_A_K_accepted=False,wall_seconds=time.monotonic()-began,CPU_seconds=time.process_time()-cpu)
 with (HERE/'structural-lower-bound.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps(dict(proof=str(HERE/'structural-lower-bound.json'),archive=archive_prefixes,live_members=live_members,roots=live_roots,fixed_floor=minimum,cap=snap['prefix_limit'],excess=out['mandatory_floor_excess'],historical_surplus=historical_surplus,all_chains=all_chains,new_event_calls=0)))
if __name__=='__main__':main()
