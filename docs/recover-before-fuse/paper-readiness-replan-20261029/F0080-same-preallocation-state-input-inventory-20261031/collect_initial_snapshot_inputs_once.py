"""Decode seven existing source witnesses only; no numerical/search oracle."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3
P=Path(__file__).resolve().parent
ROOT=P.parent
PRIOR=ROOT/'F-qualified0080-first-nonmerge-source-lineage-20261031/typed-rescore-list-v4-preparation'
DECODER=ROOT/'teacher1337-first0080-terminal-collection-20261031T0203/readback/runtime/compact_teacher_reader.py'
DECODER_SHA='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
def sha(b):return hashlib.sha256(b).hexdigest()
def ref(p):p=Path(p);b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=sha(b))
def identity(p):s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def main():
 inventory=json.loads((P/'source-bound-input-inventory.json').read_bytes())
 assert inventory['initial_snapshot_count']==7 and inventory['initial_snapshot_total_canonical_bytes']==244326
 assert ref(PRIOR/'source-lineage-readback.json')==inventory['source_lineage']
 lineage=json.loads((PRIOR/'source-lineage-readback.json').read_bytes())
 before=inventory['database_stat_before_after'];dbfile=Path(lineage['storage_source']['path']).parent/'attempt-once/sequence0080.compact.sqlite'
 assert identity(dbfile)==before and not any(Path(str(dbfile)+s).exists() for s in ('-journal','-wal','-shm'))
 assert ref(DECODER)['sha256']==DECODER_SHA
 spec=importlib.util.spec_from_file_location('qualified_independent_input_decoder',DECODER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 source=json.loads((P/'original-event10-initial-all-live-context.json').read_bytes());out=P/'initial-snapshot-inputs';out.mkdir(exist_ok=False)
 db=sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True);db.execute('PRAGMA query_only=ON');records=[];selected=None
 try:
  for item in source['all_live_snapshot_payload_inventory']:
   key=item['witness_SHA'];raw=module.decode(db,key);assert sha(raw)==key and len(raw)==item['canonical_raw_bytes'];v=json.loads(raw)
   assert set(v)=={'kind','sequence_id','nodes','revision','prefix_count','active','frontier','prefixes','slots','factors'}
   assert v['kind']=='exclusive_raw_kernel_search_snapshot_v1' and len(v['prefixes'])==v['prefix_count']
   assert len(v['slots'])==len(v['factors'])==v['nodes'];h={r[0]:r for r in v['prefixes']};assert len(h)==v['prefix_count'] and h[0][1] is None and h[0][2]==0
   assert set(v['active'])|set(v['frontier'])<=set(h)
   for row in v['prefixes']:
    assert len(row)==8
    if row[1] is not None:assert row[1] in h and h[row[1]][2]+1==row[2]
   context=source['first_allocation_context']['components'][str(item['component'])]
   assert v['nodes']==context['nodes'] and v['prefix_count']==context['prefix_count'] and len(v['frontier'])==context['frontier_count']
   f=out/(str(item['component'])+'.canonical.json');f.write_bytes(raw);records.append(dict(component=item['component'],canonical_snapshot=ref(f),original_witness_SHA=key,nodes=v['nodes'],prefix_count=v['prefix_count'],active=v['active'],frontier_count=len(v['frontier'])))
   if item['component']==41:selected=dict(output667_exists_in_initial_prefixes=667 in h,initial_active=list(v['active']),initial_prefix_count=v['prefix_count'])
 finally:db.close()
 assert identity(dbfile)==before and selected is not None
 final=lineage['current_event']['component'];selected.update(final_active=[r['handle'] for r in final['active']],output667_in_final_active=667 in [r['handle'] for r in final['active']],original_action_materialization_prefixes=final['decision']['action_materialization_prefixes'],original_action_search_steps=final['decision']['action_search_steps'],original_action_space=final['decision']['action_space'])
 r=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='qualified0080_seven_preallocation_snapshot_source_inputs_readback_v1',inventory=ref(P/'source-bound-input-inventory.json'),input_context=ref(P/'original-event10-initial-all-live-context.json'),decoder=ref(DECODER),source_collector=ref(Path(__file__)),original_database_identity_before_after=before,canonical_snapshots=records,total_raw_canonical_bytes=sum(x['canonical_snapshot']['bytes'] for x in records),all7_original_snapshot_complete_SHA_match=True,all7_source_snapshot_integer_shape_and_context_match=True,component41_selected_output_timing=selected,snapshot_does_not_include_conditional_9D_branch_states=True,full_event_prestate_checkpoint_not_claimed=True,new_search_state_factor_or_model_computation=False,new_GT_or_test_reads=False,new_counterfactual_or_experiment_execution=False,no_current_tasks_modified=True,full_F_H_I_K_A_K_accepted=False)
 with (P/'seven-source-snapshots-full-SHA-readback.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(snapshots=len(records),canonical_bytes=r['total_raw_canonical_bytes'],selected_timing=selected,counterfactual_executed=False)))
if __name__=='__main__':main()
