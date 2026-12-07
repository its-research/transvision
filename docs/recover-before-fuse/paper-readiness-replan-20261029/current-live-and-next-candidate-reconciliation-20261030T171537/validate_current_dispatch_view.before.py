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
    return dict(current_candidate_references_validated=len(replacements),duplicate_attempt_metadata_consistent=True,storage_terminal_count=len(storage['qualified_storage_sequences']),no_execution=True)
