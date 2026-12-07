"""Reject stale dispatch metadata; no platform, launch or numerical calls."""
from pathlib import Path
import hashlib,json

def ref(path):
    path=Path(path);b=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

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
    live=t['sequence0029_next_conditional_once']
    assert queue['teacher1337_remaining36']['sequence0029_next_conditional_once']['execution_started']==live['execution_started']
    assert queue['teacher3407_five_scope_supplement']['remaining_five_scope_sequences']==46-operating['current_snapshot']['teacher3407']['five_scope_sequences']
    storage=t['local_storage_series_current']
    assert len(storage['qualified_storage_sequences'])==storage['count_without_baseline0055']
    assert storage['active_sequence'] not in storage['qualified_storage_sequences']
    for sid in storage['qualified_storage_sequences']:
        proof=Path(storage['latest0072_first_launch']['path']).parent.parent/('sequence'+sid)/'complete-storage-qualified-followup.json'
        d=json.loads(proof.read_bytes());assert d['sequence']==sid and d['full_stored_and_decoded_SHA_reread_on_terminal_collection']
    assert storage['count_without_baseline0055']+storage['not_started']+1==17
    current_storage_queue=queue['teacher1337_remaining17_local_lossless_storage_after0055']
    assert current_storage_queue['current_sequence']==storage['active_sequence'], 'stale active storage sequence in operating queue'
    assert current_storage_queue['completed_sequence_ids']==storage['qualified_storage_sequences'], 'stale completed storage sequence list'
    assert current_storage_queue['remaining_unstarted']==storage['not_started'], 'stale remaining storage count'
    launch=current_storage_queue['launch'];assert ref(launch['path'])==launch
    assert json.loads(Path(launch['path']).read_bytes())['sequence']==storage['active_sequence'], 'stale launch bound to another storage sequence'
    from derive_current_queue_details import details as source_derived_queue_details
    for ident,text in source_derived_queue_details(operating).items():
        assert queue[ident]['next']==text, 'stale current observation prose '+ident
    series=t.get('remaining_series_authorization')
    if t['sequence0010_retry_state'].get('current_series_specific_authority'):
        authority=t['sequence0010_retry_state']['current_series_specific_authority']
        assert ref(authority['path'])==authority
        assert json.loads(Path(authority['path']).read_bytes())['existing_prepared0010_parser_retry_included_once']
        assert t['sequence0010_retry_state']['new_specific_reply_not_received'] is False, 'stale0010 authority status'
    return dict(current_candidate_references_validated=len(replacements),duplicate_attempt_metadata_consistent=True,storage_terminal_count=len(storage['qualified_storage_sequences']),no_execution=True)
