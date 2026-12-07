"""Read recorded selected-probe witnesses, never invoke a search/probe operation."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3
P=Path(__file__).resolve().parent
PRIOR=P.parent/'F-qualified0080-first-nonmerge-source-lineage-20261031/typed-rescore-list-v4-preparation'
DECODER=P.parent/'teacher1337-first0080-terminal-collection-20261031T0203/readback/runtime/compact_teacher_reader.py'
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(f):b=Path(f).read_bytes();return dict(path=str(Path(f).resolve()),bytes=len(b),sha256=sha(b))
def identity(f):s=f.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def main():
 inventory=json.loads((P/'source-bound-input-inventory.json').read_bytes());assert ref(P/'event10.audit.json')==inventory['raw_committed_event_payloads']['10/audit']
 audit=json.loads((P/'event10.audit.json').read_bytes());trace=audit['allocation_trace'];assert len(trace)==66
 end=next(i for i,v in enumerate(trace) if v['component']==41 and v['work_kind']=='covered_frontier_completion_proposal')
 assert end==3
 lineage=json.loads((PRIOR/'source-lineage-readback.json').read_bytes());dbfile=Path(lineage['storage_source']['path']).parent/'attempt-once/sequence0080.compact.sqlite';before=identity(dbfile);assert before==inventory['database_stat_before_after']
 assert sha(DECODER.read_bytes())=='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
 spec=importlib.util.spec_from_file_location('qualified_independent_probe_input_decoder',DECODER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 out=P/'selected-probe-source-inputs';out.mkdir(exist_ok=False);stored={};rows=[];prior_after=None
 db=sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True);db.execute('PRAGMA query_only=ON')
 try:
  for i,item in enumerate(trace[:end+1]):
   c=next(c for c in item['allocation_training']['candidates'] if c['component']==item['component']);w=c['probe_witness'];assert w['component']==item['component']==41 and w['operation']==c['operation'] and c['operation']['kind']==item['work_kind'] and c['charged_steps']==item['charged_search_steps']
   values={}
   for role in ('before','after'):
    key=w[role+'_sha256']
    if key not in stored:
     raw=module.decode(db,key);assert sha(raw)==key;f=out/(key+'.canonical.json');f.write_bytes(raw);stored[key]=ref(f)
    v=json.loads(Path(stored[key]['path']).read_bytes());assert v['nodes']==188;values[role]=v
   a,b=values['before'],values['after']
   assert prior_after is None or prior_after==w['before_sha256'];prior_after=w['after_sha256']
   ah={v[0]:v for v in a['prefixes']};bh={v[0]:v for v in b['prefixes']};assert all(bh.get(h)==v for h,v in ah.items())
   assert a['factors']==b['factors'] and a['slots']==b['slots'] and a['revision']==b['revision']
   rows.append(dict(trace_index=i,component=41,recorded_kind=item['work_kind'],recorded_operation=c['operation'],recorded_charged_steps=item['charged_search_steps'],before=stored[w['before_sha256']],after=stored[w['after_sha256']],prefixes_before=a['prefix_count'],prefixes_after=b['prefix_count'],handle667_before=667 in ah,handle667_after=667 in bh,handle667_active_after=667 in b['active'],base_depth_before=ah[c['operation']['base']][2]))
 finally:db.close()
 assert identity(dbfile)==before
 assert rows[0]['before']['sha256']==audit['initial_search_witnesses']['components']['41']
 assert [v['recorded_charged_steps'] for v in rows]==[13,13,13,155]
 assert not any(v['handle667_after'] for v in rows[:3]) and not rows[3]['handle667_before'] and rows[3]['handle667_after'] and rows[3]['handle667_active_after']
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_selected_probe_existing_snapshot_generation_chain_v1',inventory=ref(P/'source-bound-input-inventory.json'),full_original_event10_audit=ref(P/'event10.audit.json'),decoder=ref(DECODER),source_reader=ref(Path(__file__)),recorded_selected_probe_chain=rows,unique_existing_snapshot_payloads=list(stored.values()),canonical_snapshot_bytes=sum(v['bytes'] for v in stored.values()),all_original66_selection_records_preserved_in_source=True,selected_four_steps_charged194_of_event256=True,prior_three_history_suffix_steps_only_append13_new_nodes_each=True,covered_frontier_completion_before_node_depth=rows[3]['base_depth_before'],recorded_completion155_steps_first_contains_new667=True,new_handle667_already_active_in_selected_probe_after=True,recorded_probe_after_is_not_a_new_executed_counterfactual=True,whole_original_independent_trajectory_qualification_inherited_from0080_only=True,no_new_numeric_probe_state_factor_or_model_calls=True,GT_gain_or_same_prestate_search_off_effect_not_proven=True,full_F_H_I_K_A_K_complete=False)
 with (P/'selected-probe-existing-source-chain.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(snapshot_files=len(stored),steps=[dict(index=v['trace_index'],kind=v['recorded_kind'],charged=v['recorded_charged_steps'],prefix_counts=[v['prefixes_before'],v['prefixes_after']],base_depth=v['base_depth_before'],has667=v['handle667_after']) for v in rows],counterfactual_executed=False)))
if __name__=='__main__':main()
