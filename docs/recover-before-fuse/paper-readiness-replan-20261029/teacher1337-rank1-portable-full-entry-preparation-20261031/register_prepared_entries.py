"""Reconcile new unused source-ready entries without dispatch or qualification."""
from pathlib import Path
import copy, datetime, hashlib, json

HERE=Path(__file__).resolve().parent
PLAN=HERE.parent

def ref(path):
    path=Path(path).resolve();b=path.read_bytes()
    return dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def checked(pin):
    assert ref(pin['path'])==pin
    return json.loads(Path(pin['path']).read_bytes())

def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    ready=json.loads((HERE/'four-ready-portable-full-entries.json').read_bytes())
    assert len(ready['preparations'])==4 and len(ready['cross_sequence_rejections'])==12
    op_path=PLAN/'operating-plan-current.json';op=json.loads(op_path.read_bytes());t=op['current_snapshot']['teacher1337']
    q=next(v for v in op['operating_queue'] if v['id']=='teacher1337_remaining36')
    before=t['unused_complete_entry_current_index'];old=checked(before)
    assert t['full_sequences']==15 and t['remaining']==31 and t['current_active_sequence_attempt']['sequence']=='0016'
    assert len(old['unused_full_entry_preparations'])==old['prepared_count']==old['unused_complete_entry_count']==12
    new=copy.deepcopy(old);added=[]
    for pin in ready['preparations']:
        prep=checked(pin);sid=prep['sequence'];folder=Path(pin['path']).parent
        assert prep['stage_or_execution_attempts']==0 and prep['source_archive_rank']==1
        for key in ('contract','manifest','controller','collector','runner','preflight','source_controls','once_controls','actual_storage_guards','collector_identity_controls'):
            assert ref(prep[key]['path'])==prep[key]
        source=checked(prep['source_controls']);assert source['passed']==44 and source['all4_proofs_load_portably_without_original_path_access']
        assert checked(prep['once_controls'])['passed']==28
        assert checked(prep['collector_identity_controls'])['passed']==7
        storage=checked(prep['actual_storage_collection']);assert storage['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and not storage['new_numerical_acceptance']
        for name in ('stage-local-once-request.json','preflight-local-once-request.json','numeric-local-once-request.json'):
            assert not (folder/name).exists()
        grant=checked(prep['human_series_authority']);assert prep['same_once_slot'] in grant['slots']
        assert not any(row['sequence']==sid for row in new['unused_full_entry_preparations'])
        new['unused_full_entry_preparations'].append(dict(sequence=sid,complete_preparation=pin,events=prep['events'],factor_rows=prep['factor_rows'],
            stage_bytes=prep['stage_bytes'],stage_files=23,decoded_identity_bytes=prep['physical_file_identity_bytes'],
            physical_transport_cap_bytes=prep['physical_file_identity_bytes'],prepared_only=True,attempts=0,source_format=prep['source_receipt_format']))
        added.append(sid);t['sequence'+sid+'_complete_entry_preparation']=pin;q['sequence'+sid+'_preparation']=pin
    assert added==['0022','0035','0050','0082']
    now=datetime.datetime.now().astimezone().isoformat()
    new.update(at=now,previous_index=before,prepared_count=16,unused_complete_entry_count=16,newly_prepared_sources=ready['preparations'],
               serial_tail=old['serial_tail']+added,local_rank1_portable_source_controls=ref(HERE/'four-ready-portable-full-entries.json'),
               new_source_transfer_or_numerical_calls=0,new_qualified_sequences=0,numeric_oracles_executed=False)
    path=HERE/'current-sixteen-unused-full-entry-index.json';save(path,new)
    save(HERE/'operating-plan-before-registering-rank1.json',json.loads(op_path.read_bytes()))
    for key,value in list(q.items()):
        if value==before:q[key]=ref(path)
    t['unused_complete_entry_current_index']=ref(path)
    q['new_serial_tail_after0004']=added
    op['evidence_refs']['teacher1337_rank1_four_portable_full_entries']=ref(HERE/'four-ready-portable-full-entries.json')
    op['evidence_refs']['teacher1337_current_sixteen_unused_full_entries']=ref(path)
    op['at']=now
    op_path.write_text(json.dumps(op,ensure_ascii=False,indent=2)+'\n')
    step=dict(at=now,kind='bounded_goal_step_evidence_v1',classification='progress',previous_goal_turn_classification='progress',
        reason='Four original rank1 full-scope entries now source-admitted with actual local42-file/49-member proof, portable4 metadata copies, unchanged six-oracle/factor math,44source controls and28once guards each; active0016/0068 original waits confirmed live. No new attempt or qualification inferred.',
        new_evidence=[ref(HERE/'four-ready-portable-full-entries.json'),ref(path)],current_live_evidence=[],
        new_numeric_acceptance=False,new_numeric_run_started=False,new_source_transfer_started=False,new_qualified_sequences=0,goal_complete=False)
    save(HERE/'bounded-step.json',step)
    print(json.dumps(dict(ready_unused_entries=16,new_entries=added,events=sum(checked(pin)['events'] for pin in ready['preparations']),
        factor_rows=sum(checked(pin)['factor_rows'] for pin in ready['preparations']),step=str(HERE/'bounded-step.json'),no_experiment_calls=True)))

if __name__=='__main__':main()
