from pathlib import Path
import datetime
TASK='da292c8e4a084b689f8b1daedbc42cbd'
SOURCE_RECEIPT='122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
def source_gates(receipt, completion, grant, contract, current_registration):
    """Pure strict metadata gates; tested with changed real receipt fields."""
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == 'teacher1337_future17_canonical_source_verify_only_once_per_rank'
    assert grant['source_task'] == TASK and grant['execution_count_per_rank'] == 1
    assert grant['source_GET_only_on112'] is True and grant['payload_storage_allowed'] is False
    assert grant['numeric_execution_allowed'] is False and grant['automatic_retry'] is False
    row = next(r for r in grant['rows'] if r['rank'] == 1)
    registration = row['registered_artifact']
    assert registration['artifact'] == contract['artifact'] == 'replay-rank1'
    assert registration['bytes'] == contract['archive_bytes']
    assert registration['sha256'] == contract['archive_sha256']
    assert receipt['source_task'] == completion['source_task'] == TASK
    assert receipt['rank'] == completion['rank'] == 1
    assert receipt['registration_before'] == completion['before']
    for field in ['before', 'after']:
        observed = completion[field]
        assert observed['source_task'] == TASK and observed['status'] == 'completed'
        assert observed['artifact'] == registration['artifact']
        assert observed['bytes'] == registration['bytes'] and observed['sha256'] == registration['sha256']
    for key in ['source_task', 'status', 'artifact', 'bytes', 'sha256', 'url']:
        assert completion['before'][key] == completion['after'][key] == current_registration[key]
    assert completion['registered_artifact_before_after_unchanged'] is True
    assert completion['all_original_archive_and_member_SHA_verified'] is True
    seal = completion['saved_receipt_remote_SHA']
    assert seal['saved_receipt_SHA_verified_on112'] is True and seal['sha256'] == SOURCE_RECEIPT
    assert receipt['no_payload_files_created'] is True and receipt['numeric_execution'] is False
    assert receipt['Mac_payload_currentness_verified'] is False
    assert completion['Mac_payload_currentness_verified'] is False
    assert receipt['automatic_retry'] is False and completion['automatic_retry'] is False
    assert receipt['full_scoped_acceptance'] is False and completion['full_scoped_acceptance'] is False
    proof = receipt['proof']
    assert proof['canonical_registered_source_selected_stream_SHA_passed'] is True
    assert proof['receiver_payload_files_created'] is False and proof['source_archive_materialized'] is False
    assert proof['numeric_or_model_executed'] is False and proof['source_deleted'] is False
    producer = proof['original_frozen_producer_proof']
    assert producer['complete_archive_bytes'] == registration['bytes']
    assert producer['complete_archive_sha256'] == registration['sha256']
    assert producer['all_original_file_members_SHA_passed'] == row['full_archive_file_members'] == 42
    assert producer['all_original_directory_members_checked'] == row['full_archive_directory_members'] == 7
    assert producer['sequences'] == row['sequences'] == ['0022', '0035', '0050', '0068', '0082']
    selected = row['selected_members']
    expected = {k: {q: v[q] for q in ['bytes', 'sha256']} for k, v in selected.items()}
    assert len(expected) == 35 and proof['independently_received_members'] == expected
    actual = {r['name']: {q: r[q] for q in ['bytes', 'sha256']} for r in producer['selected_members']}
    assert len(actual) == len(producer['selected_members']) == 35 and actual == expected
    assert producer['selected_payload_bytes'] == row['selected_bytes'] == sum(r['bytes'] for r in actual.values())
    for key in ['source_archive_materialized', 'selected_payload_materialized_on_sender',
                'numeric_execution', 'source_deleted', 'automatic_retry']:
        assert producer[key] is False
    names = {'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
             'resources.json', 'sequence-0.sqlite', 'timings.json'}
    original = contract['original_files']
    assert len(original) == 7 and {Path(r['archive_member']).name for r in original} == names
    assert {r['archive_member'] for r in original} == {'rank-1/0035/' + n for n in names}
    for item in original:
        assert expected[item['archive_member']] == {q: item[q] for q in ['bytes', 'sha256']}
    database = next(r for r in original if r['archive_member'].endswith('/sequence-0.sqlite'))
    assert database == contract['original_database']
    assert database['sha256'] == 'b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118'
    stamps = [datetime.datetime.fromisoformat(v) for v in [completion['before']['observed_at'],
              receipt['started_at'], receipt['finished_at'], completion['after']['observed_at']]]
    assert all(t.tzinfo is not None for t in stamps) and stamps == sorted(stamps)
    assert 0 <= (stamps[1] - stamps[0]).total_seconds() <= 120
    assert 0 <= (stamps[3] - stamps[2]).total_seconds() <= 120
    current = datetime.datetime.fromisoformat(current_registration['observed_at'])
    age = (datetime.datetime.now(datetime.timezone.utc) - current).total_seconds()
    assert -10 <= age <= 120 and receipt['wall_seconds'] > 0
    return dict(protocol='canonical_registered_archive_and_independent_selected_stream_SHA_v1',
                source_task=TASK, rank=1, sequence='0035', source_seven_members=7,
                whole_archive_file_members=42, selected_members=35,
                Mac_payload_currentness_verified=False, original_source_headers_unchanged=True)
