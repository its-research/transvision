"""Linux metadata consumer for the NEW canonical-source-only receipt protocol.

This does not accept numerics, local Mac copy identity, or a complete teacher.
Keep original Mac-stream readers unchanged. Future full joins must explicitly
bind this new protocol to unchanged original numeric/compaction/source gates.
"""
import hashlib
import json
import platform

TASK='da292c8e4a084b689f8b1daedbc42cbd'
WORKER_SHA='902c16dfba39c16e3e056847bbc9fdbf245a81a808808b817693d5ea350677d5'
CONTROLLER_SHA='94137394bb0040ee7190a8c934bffb8b4b77189b2e161eecb90cb5108f82d721'
PROTOCOL='registered_canonical_stream_verify_only_v1'


def validate_canonical_source7(sequence, expected_original7, inventory, row, grant,
                               attempt, stream_receipt_text, complete, authorization_text):
    assert platform.system()=='Linux','Receipt SHA/checks must run on Linux'
    assert type(sequence) is str and len(sequence)==4 and sequence.isdecimal()
    assert sequence in row['sequences']
    rank=row['rank'];reg=row['registered_artifact']
    assert reg['artifact']=='replay-rank%d'%rank
    assert inv_match(inventory,reg)
    assert type(expected_original7) is list and len(expected_original7)==7
    inventory_files={r['name']:r for r in inventory['files']}
    assert len(inventory_files)==len(inventory['files'])
    expected={r['archive_member']:{'bytes':r['bytes'],'sha256':r['sha256']} for r in expected_original7}
    names={'audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json'}
    prefix='rank-%d/%s/'%(rank,sequence)
    assert set(expected)=={prefix+n for n in names}
    for key,value in expected.items():
        assert type(value['bytes']) is int and value['bytes']>=0
        assert value=={k:row['selected_members'][key][k] for k in ['bytes','sha256']}
        assert value=={k:inventory_files[key][k] for k in ['bytes','sha256']}
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope']=='teacher1337_future17_canonical_source_verify_only_once_per_rank'
    assert grant['source_task']==TASK and grant['execution_count_per_rank']==1
    assert grant['automatic_retry'] is False and grant['payload_storage_allowed'] is False
    assert grant['numeric_execution_allowed'] is False and grant['source_GET_only_on112'] is True
    assert grant['worker_SHA256']==WORKER_SHA and grant['controller_SHA256']==CONTROLLER_SHA
    assert row in grant['rows']
    assert attempt['rank']==rank and attempt['automatic_retry'] is False
    pins=attempt['code_SHA_on112']
    assert pins['worker']==WORKER_SHA and pins['controller']==CONTROLLER_SHA
    assert pins['authorization']==attempt['authorization_SHA256']
    assert json.loads(authorization_text)==grant
    assert pins['authorization']==hashlib.sha256(authorization_text.encode()).hexdigest()
    # Preserve exact grant bytes without allowing the consumer to normalize their serialization.
    raw=stream_receipt_text.encode();seal=complete['saved_receipt_remote_SHA']
    assert seal['saved_receipt_SHA_verified_on112'] is True
    assert seal['bytes']==len(raw) and seal['sha256']==hashlib.sha256(raw).hexdigest()
    stream=json.loads(raw)
    assert complete['source_task']==stream['source_task']==TASK
    assert complete['rank']==stream['rank']==rank
    assert complete['registered_artifact_before_after_unchanged'] is True
    before=complete['before'];after=complete['after']
    for b in [before,after,stream['registration_before']]:
        assert b['source_task']==TASK and b['status']=='completed'
        assert b['artifact']==reg['artifact'] and b['bytes']==reg['bytes'] and b['sha256']==reg['sha256']
    assert all(before[k]==after[k] for k in ['source_task','status','artifact','bytes','sha256','url'])
    assert stream['registration_before']==before
    assert complete['all_original_archive_and_member_SHA_verified'] is True
    assert complete['final_source_protocol_join_still_required'] is True
    assert complete['numeric_acceptance'] is False and complete['full_scoped_acceptance'] is False
    assert stream['numeric_execution'] is False and stream['full_scoped_acceptance'] is False
    assert stream['no_payload_files_created'] is True
    assert stream['source_protocol_final_join_still_required'] is True
    assert complete['automatic_retry'] is stream['automatic_retry'] is False
    proof=stream['proof'];original=proof['original_frozen_producer_proof']
    assert proof['canonical_registered_source_selected_stream_SHA_passed'] is True
    assert proof['numeric_or_model_executed'] is False and proof['source_deleted'] is False
    assert proof['receiver_payload_files_created'] is False and proof['source_archive_materialized'] is False
    assert proof['source_protocol_final_join_still_required'] is True and proof['full_scoped_acceptance'] is False
    assert complete['Mac_payload_currentness_verified'] is stream['Mac_payload_currentness_verified'] is proof['Mac_payload_currentness_verified'] is False
    assert original['sequences']==row['sequences']
    assert original['complete_archive_bytes']==reg['bytes'] and original['complete_archive_sha256']==reg['sha256']
    assert original['all_original_file_members_SHA_passed']==len(inventory['files'])==row['full_archive_file_members']
    all_selected={n:{k:r[k] for k in ['bytes','sha256']} for n,r in row['selected_members'].items()}
    assert proof['independently_received_members']==all_selected
    original_selected={r['name']:{k:r[k] for k in ['bytes','sha256']} for r in original['selected_members']}
    assert len(original_selected)==len(original['selected_members']) and original_selected==all_selected
    assert original['selected_payload_bytes']==sum(r['bytes'] for r in all_selected.values())==row['selected_bytes']
    assert original['source_archive_materialized'] is original['selected_payload_materialized_on_sender'] is False
    assert original['numeric_execution'] is original['source_deleted'] is original['automatic_retry'] is False
    return dict(sequence=sequence,rank=rank,source_protocol=PROTOCOL,
                all7_canonical_registered_source_SHA_verified=True,
                local_Mac_original7_currentness_verified=False,
                original_numeric_checks_still_required=True,
                lossless_original_to_compact_binding_still_required=True,
                current_registration_recheck_at_final_join_still_required=True,
                full_scoped_acceptance=False,full46_accepted=False,
                priority_training_admitted=False,numeric_or_model_reexecuted=False,
                Mac_numeric_or_SHA_work=False)


def inv_match(inventory,reg):
    return inventory['archive_bytes']==reg['bytes'] and inventory['archive_sha256']==reg['sha256']
