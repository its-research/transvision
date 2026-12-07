"""Reject stale dispatch metadata; no platform, launch or numerical calls."""
from pathlib import Path
import hashlib,json

def ref(path):
    path=Path(path);b=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def validate_storage_counters(storage,queue):
    qualified=storage['qualified_storage_sequences'];active=storage['active_sequence']
    interrupted=storage.get('interrupted_sequence')
    assert len(qualified)==len(set(qualified))==storage['count_without_baseline0055']
    assert storage['not_started']>=0 and active not in qualified and interrupted not in qualified
    assert not (active is not None and interrupted is not None)
    assert len(qualified)+storage['not_started']+int(active is not None)+int(interrupted is not None)==17
    assert queue['current_sequence']==active and queue.get('interrupted_sequence')==interrupted
    assert queue['completed_sequence_ids']==qualified
    assert queue['remaining_unstarted']==storage['not_started']
    if interrupted is not None:
        assert active is None and isinstance(interrupted,str) and len(interrupted)==4 and interrupted.isdigit()
        assert queue['category']=='resource_or_dependency_wait'
        pin=storage['interruption_evidence'];assert ref(pin['path'])==pin
        proof=json.loads(Path(pin['path']).read_bytes())
        assert proof['expected_PID']==73991 and proof['actual_ps_returncode']==1 and not proof['actual_ps_stdout'].strip()
        assert proof['source_launch']==queue['launch'] and json.loads(Path(queue['launch']['path']).read_bytes())['sequence']==interrupted
        assert not proof['qualified_storage_completion'] and proof['original_storage_exit_code_unknown'] and not proof['automatic_retry']
    elif active is None:
        assert len(qualified)==17 and storage['not_started']==0 and queue['category']=='completed'
    else:
        assert isinstance(active,str) and len(active)==4 and active.isdigit()
        assert queue['category']=='in_progress'
    return dict(all17_final_collections_required=active is None and interrupted is None,active_storage_cases=int(active is not None),interrupted_storage_cases=int(interrupted is not None))

def validate(operating):
    t=operating['current_snapshot']['teacher1337']
    replacements={r['sequence']:r['current_preparation'] for r in t['unused_sequence_current_preparation_replacements']}
    for pin in replacements.values():
        assert ref(pin['path'])==pin
        prep=json.loads(Path(pin['path']).read_bytes())
        for k in ('contract','manifest','controller','collector'):
            assert ref(prep[k]['path'])==prep[k]
        assert prep['stage_or_execution_attempts']==0
    def inspect(node):
        if isinstance(node,dict):
            for k,v in node.items():
                if isinstance(v,dict) and 'path' in v and Path(v['path']).name=='complete-entry-and-collection-preparation.json':
                    for sid,pin in replacements.items():
                        if ('sequence'+sid) in v['path']:
                            assert v==pin, 'stale current candidate '+sid
                inspect(v)
        elif isinstance(node,list):
            for v in node:inspect(v)
    inspect(operating['operating_queue'])
    queue={r['id']:r for r in operating['operating_queue']}
    control=queue.get('F0080_full7_generated_search_control_once')
    if control and control['category']=='completed':
        assert control['first_execution_authority_received'] and control['numeric_execution'] and control['authority_consumed_once'], 'stale completed full7 control execution metadata'
        assert control['evidence']==control['complete_readback']
        pin=control['authorization'];assert ref(pin['path'])==pin
        grant=json.loads(Path(pin['path']).read_bytes());assert grant['approved'] and grant['direct_human_reply_received'] and grant['attempts']==1 and not grant['automatic_retry']
        pin=control['complete_readback'];assert ref(pin['path'])==pin
        done=json.loads(Path(pin['path']).read_bytes());assert done['actual_exit_code']==0 and done['authorization']==control['authorization']
        assert done['control_full7_shared_budget_and_independent_trace_verified'] and not done['formal_same_resource_cost_or_full_F_H_I_K_A_K_accepted']
    live=t['sequence0029_next_conditional_once']
    assert queue['teacher1337_remaining36']['sequence0029_next_conditional_once']['execution_started']==live['execution_started']
    assert queue['teacher3407_five_scope_supplement']['remaining_five_scope_sequences']==46-operating['current_snapshot']['teacher3407']['five_scope_sequences']
    storage=t['local_storage_series_current']
    assert len(storage['qualified_storage_sequences'])==storage['count_without_baseline0055']
    assert storage['active_sequence'] not in storage['qualified_storage_sequences']
    for sid in storage['qualified_storage_sequences']:
        completed_retry=storage.get('completed_specific_retry_records',{}).get(sid)
        if completed_retry:
            for pin in completed_retry.values():assert ref(pin['path'])==pin
            grant=json.loads(Path(completed_retry['authorization']['path']).read_bytes())
            assert grant['approved'] and grant['direct_human_reply_received'] and grant['execution_count']==1 and not grant['automatic_retry']
            assert grant['scope']=='teacher1337_sequence0005_local_storage_interruption_retry_once' and sid=='0005'
            manifest=json.loads(Path(completed_retry['manifest']['path']).read_bytes());row=next(v for v in manifest['entries'] if v['sequence']==sid)
            assert completed_retry['manifest']['sha256']==grant['manifest_SHA']
            assert row['entry']['sha256']==grant['source_entry_SHA'] and row['preparation']['sha256']==grant['preparation_SHA']
            launch=json.loads(Path(completed_retry['launch']['path']).read_bytes());assert launch['authorization']==completed_retry['authorization'] and launch['entry_sha256']==grant['source_entry_SHA'] and launch['dispatcher_SHA']==grant['dispatcher_SHA']
            assert grant['preserve_original7_and_interrupted_database_and_journal'] and grant['no_numerical_model_or_cross_host_execution'] and grant['local_lossless_storage_only']
            prior_pin=manifest['previous_current_manifest'];assert ref(prior_pin['path'])==prior_pin
            before={v['sequence']:v for v in json.loads(Path(prior_pin['path']).read_bytes())['entries']};after={v['sequence']:v for v in manifest['entries']}
            assert len(before)==len(after)==17 and set(before)==set(after) and all(before[k]==after[k] for k in before if k!='0005')
            proof=Path(completed_retry['receipt']['path'])
            assert json.loads(proof.read_bytes())['source_preparation']==row['preparation']
        else:
            proof=Path(storage['latest0072_first_launch']['path']).parent.parent/('sequence'+sid)/'complete-storage-qualified-followup.json'
        d=json.loads(proof.read_bytes());assert d['sequence']==sid and d['full_stored_and_decoded_SHA_reread_on_terminal_collection']
    current_storage_queue=queue['teacher1337_remaining17_local_lossless_storage_after0055']
    validate_storage_counters(storage,current_storage_queue)
    assert current_storage_queue['current_sequence']==storage['active_sequence'], 'stale active storage sequence in operating queue'
    assert current_storage_queue['completed_sequence_ids']==storage['qualified_storage_sequences'], 'stale completed storage sequence list'
    assert current_storage_queue['remaining_unstarted']==storage['not_started'], 'stale remaining storage count'
    launch=current_storage_queue['launch'];assert ref(launch['path'])==launch
    if storage['active_sequence'] is not None:
        assert json.loads(Path(launch['path']).read_bytes())['sequence']==storage['active_sequence'], 'stale launch bound to another storage sequence'
    if storage.get('active_retry_authorization'):
        pin=storage['active_retry_authorization'];assert ref(pin['path'])==pin
        a=json.loads(Path(pin['path']).read_bytes());assert a['approved'] and a['direct_human_reply_received'] and a['execution_count']==1 and not a['automatic_retry']
        assert a['scope']=='teacher1337_sequence0005_local_storage_interruption_retry_once'
        assert storage['active_sequence']==a['sequence']=='0005' and a['seed']==1337
        assert current_storage_queue['retry_authorization']==pin
        manifest_pin=storage['active_source_aware_manifest'];assert ref(manifest_pin['path'])==manifest_pin and manifest_pin['sha256']==a['manifest_SHA']
        manifest=json.loads(Path(manifest_pin['path']).read_bytes());row=next(v for v in manifest['entries'] if v['sequence']=='0005')
        assert ref(row['entry']['path'])==row['entry'] and row['entry']['sha256']==a['source_entry_SHA']
        assert ref(row['preparation']['path'])==row['preparation'] and row['preparation']['sha256']==a['preparation_SHA']
        launch_value=json.loads(Path(launch['path']).read_bytes());assert launch_value['entry_sha256']==a['source_entry_SHA'] and launch_value['dispatcher_SHA']==a['dispatcher_SHA'] and launch_value['authorization']==pin
        assert a['preserve_original7_and_interrupted_database_and_journal'] and a['no_numerical_model_or_cross_host_execution'] and a['local_lossless_storage_only']
        prior_pin=manifest['previous_current_manifest'];assert ref(prior_pin['path'])==prior_pin
        prior=json.loads(Path(prior_pin['path']).read_bytes());before={v['sequence']:v for v in prior['entries']};after={v['sequence']:v for v in manifest['entries']}
        assert len(before)==len(after)==17 and set(before)==set(after) and all(before[k]==after[k] for k in before if k!='0005')
    from derive_current_queue_details import details as source_derived_queue_details
    for ident,text in source_derived_queue_details(operating).items():
        assert queue[ident]['next']==text, 'stale current observation prose '+ident
    from derive_current_queue_details import states as source_derived_queue_states
    for ident,state in source_derived_queue_states(operating).items():
        assert queue[ident]['state']==state, 'stale current observation state '+ident
    from derive_current_queue_details import current_bindings as source_derived_current_bindings
    for ident,fields in source_derived_current_bindings(operating).items():
        for key,value in fields.items():
            assert queue[ident].get(key)==value, 'stale current observation binding '+ident+'/'+key
    series=t.get('remaining_series_authorization')
    if t['sequence0010_retry_state'].get('current_series_specific_authority'):
        authority=t['sequence0010_retry_state']['current_series_specific_authority']
        assert ref(authority['path'])==authority
        assert json.loads(Path(authority['path']).read_bytes())['existing_prepared0010_parser_retry_included_once']
        assert t['sequence0010_retry_state']['new_specific_reply_not_received'] is False, 'stale0010 authority status'
    return dict(current_candidate_references_validated=len(replacements),duplicate_attempt_metadata_consistent=True,storage_terminal_count=len(storage['qualified_storage_sequences']),no_execution=True)
