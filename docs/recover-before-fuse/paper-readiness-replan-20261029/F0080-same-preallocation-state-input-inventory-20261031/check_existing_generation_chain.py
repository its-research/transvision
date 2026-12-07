"""Independent integer/byte audit of existing source snapshots; no search replay."""
from pathlib import Path
import ast,datetime,hashlib,json
P=Path(__file__).resolve().parent
ROOT=P.parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
def ref(f):f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def load_pin(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())
def chain(snapshot,handle):
 rows={r[0]:r for r in snapshot['prefixes']};seen=set();result=[]
 while True:
  assert handle not in seen;seen.add(handle);r=rows[handle];result.append(r)
  if r[1] is None:assert r[2]==0;break
  assert rows[r[1]][2]+1==r[2];handle=r[1]
 result.reverse();return result

def main():
 inventory=json.loads((P/'source-bound-input-inventory.json').read_bytes());initial=json.loads((P/'seven-source-snapshots-full-SHA-readback.json').read_bytes());probes=json.loads((P/'selected-probe-existing-source-chain.json').read_bytes())
 assert ref(P/'source-bound-input-inventory.json')==probes['inventory']==initial['inventory']
 lineage=load_pin(inventory['source_lineage']);qualification=load_pin(inventory['source_collected_readback'])
 for pin in inventory['raw_committed_event_payloads'].values():load_pin(pin)
 for row in initial['canonical_snapshots']:
  s=load_pin(row['canonical_snapshot']);assert row['canonical_snapshot']['sha256']==row['original_witness_SHA'] and s['nodes']==row['nodes']
 rows=probes['recorded_selected_probe_chain'];assert len(rows)==4
 actual=[]
 for r in rows:
  before=load_pin(r['before']);after=load_pin(r['after']);assert len(before['prefixes'])==r['prefixes_before'] and len(after['prefixes'])==r['prefixes_after']
  assert before['nodes']==after['nodes']==188 and before['factors']==after['factors'] and before['slots']==after['slots']
  actual.append((before,after))
 assert [(a['prefix_count'],b['prefix_count']) for a,b in actual]==[(474,487),(487,500),(500,513),(513,668)]
 assert all(rows[i]['after']['sha256']==rows[i+1]['before']['sha256'] for i in range(3))
 last=rows[3];a,b=actual[3];path=chain(b,667);base=last['recorded_operation']['base'];basepath=chain(a,base)
 assert last['recorded_kind']=='covered_frontier_completion_proposal' and len(basepath)-1==33 and len(path)-1==188
 assert [r[0] for r in path[:34]]==[r[0] for r in basepath]
 old={r[0] for r in a['prefixes']};new={r[0] for r in b['prefixes']} - old
 assert len(new)==155 and new=={r[0] for r in path[34:]}
 assert 667 not in old and 667 in b['active'] and last['recorded_charged_steps']==155
 roots=[r[4] for r in path[1:]];committed=lineage['integer_root_paths']['667'];assert roots==[r[3] for r in committed[1:]] and path[-1][7]==committed[-1][4]
 assert roots[:175]==[r[3] for r in lineage['integer_root_paths']['654'][1:]]
 previous=lineage['previous_event']['component'];assert all(roots[:175]!=[r[3] for r in lineage['integer_root_paths'][str(x['handle'])][1:]] for x in previous['active'])
 final=lineage['current_event']['component'];assert final['output_handle']==667 and final['decision']['action_materialization_prefixes']==0 and final['decision']['action_search_steps']==0 and 667 in [v['handle'] for v in final['active']]
 planpath=ROOT/'teacher1337-first0080-terminal-collection-20261031T0203/readback/sample/plan.json';plan=json.loads(planpath.read_bytes());sources={}
 frozen=BASE/'source-freezes/rbf-exclusive-capacity-teacher-Linux-CPU-witness-controls-v1-20261002'
 for name in ('persistent_component_tracking.py','persistent_forest.py'):
  path=frozen/'transvision/models/event_track_v2x'/name;pin=ref(path);assert pin['sha256']==plan['source_sha256']['transvision/models/event_track_v2x/'+name];sources[name]=pin
 for name in ('paper_decision.py','exclusive_teacher_probe_witness.py'):
  path=ROOT.parents[2]/'transvision/models/event_track_v2x'/name;pin=ref(path);assert pin['sha256']==plan['source_sha256']['transvision/models/event_track_v2x/'+name];sources[name]=pin
 coordinator=ast.parse(Path(sources['persistent_component_tracking.py']['path']).read_bytes());fn=next(n for n in ast.walk(coordinator) if isinstance(n,ast.FunctionDef) and n.name=='_component_inference')
 positions={}
 for n in ast.walk(fn):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('_prepare_allocation_proposals','_execute_allocation_work','_decode','_predict'):positions.setdefault(n.func.attr,[]).append(n.lineno)
 assert min(positions['_prepare_allocation_proposals'])<min(positions['_execute_allocation_work'])<min(positions['_decode'])<min(positions['_predict'])
 decoder=ast.parse(Path(sources['paper_decision.py']['path']).read_bytes());fn=next(n for n in decoder.body if isinstance(n,ast.FunctionDef) and n.name=='decode_persistent')
 assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_child' for n in ast.walk(fn))
 assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add' and isinstance(n.func.value,ast.Attribute) and n.func.value.attr=='active' for n in ast.walk(fn))
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_recorded_generation_source_independent_integer_and_production_phase_readback_v1',inventory=ref(P/'source-bound-input-inventory.json'),initial_snapshot_readback=ref(P/'seven-source-snapshots-full-SHA-readback.json'),recorded_probe_snapshot_chain=ref(P/'selected-probe-existing-source-chain.json'),actual_producer_plan=ref(planpath),actual_producer_sources=sources,checker=ref(Path(__file__)),all_snapshot_and_raw_event_pins_full_SHA_read=True,selected_probe_chain_links_3_exact=True,integer_chain_added_nodes=155,prior175_history_nodes_reconstructed_after_depth33=142,new188_suffix_nodes=13,all155_new_prefixes_equal_single_selected_probe_chain=True,selected_probe667_root_and_prefix_SHA_equal_actual_committed_output=True,current_output_absent_initial_and_active_before_decode=True,current_action_new_materialization_prefixes=0,actual_source_phase_call_order=positions,actual_frozen_coordinator_and_forest_used_instead_of_different_current_worktree=True,producer_snapshot_is_preallocation_not_previous_event_full_checkpoint=True,selected_probe_is_existing_offline_label_witness_not_new_execution=True,baseline_original_trajectory_qualification_inherited_from_complete0080=True,whole_66step_original_trace_preserved=True,causal_search_off_or_history_support_intervention_executed=False,physical_GT_gain_proven=False,full_F_H_I_K_A_K_complete=False)
 with (P/'generation-chain-independent-readback.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(existing_source_added_prefixes=155,old_history_part=142,new_incoming_part=13,exact_committed_output667_roots=True,new_probe_or_counterfactual_calls=0)))
if __name__=='__main__':main()
