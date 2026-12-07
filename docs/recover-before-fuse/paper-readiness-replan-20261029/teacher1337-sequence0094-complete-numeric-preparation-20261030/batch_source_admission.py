"""Admit the actual original rank5 batch receipt, without inventing direct receipts."""
from pathlib import PurePosixPath


def admit_batch_source(source, terminal, contract):
    sid = contract['sequence_id']
    assert sid == source['sequence'] == '0094'
    assert source['seed'] == contract['seed'] == 1337
    assert source['source_task'] == contract['task_id'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert source['events'] == contract['expected_events'] == 198
    assert source['expected_factor_rows_not_executed'] == contract['expected_factor_rows'] == 11314
    batch = terminal['contract']
    proof = terminal['result']['whole_archive_proof']
    assert batch['source_task'] == contract['task_id']
    assert batch['rank'] == 5 and batch['artifact_key'] == contract['artifact'] == 'replay-rank5'
    assert batch['registered_archive_bytes'] == proof['complete_archive_bytes'] == contract['archive_bytes']
    assert batch['registered_archive_sha256'] == proof['complete_archive_sha256'] == contract['archive_sha256']
    assert terminal['actual_SSH_exit_code'] == 0
    assert terminal['registered_identity_before_and_after_passed'] is True
    assert terminal['result']['all_selected_original_member_SHA_reread'] is True
    assert proof['all_original_file_members_SHA_passed'] == batch['all_original_file_members_to_verify'] == 42
    assert proof['all_original_directory_members_checked'] == batch['all_original_directory_members_to_verify'] == 7
    assert batch['sequences'] == terminal['result']['sequences'] == proof['sequences']
    assert sid in batch['sequences']
    rows = terminal['result']['files']
    assert len(rows) == batch['selected_member_count'] == 28
    assert len({r['archive_member'] for r in rows}) == len(rows)
    assert sum(r['bytes'] for r in rows) == terminal['result']['payload_bytes'] == batch['selected_original_bytes']
    assert set(batch['selected_members']) == {r['archive_member'] for r in rows}
    streamed = {r['name']: r for r in proof['selected_members']}
    assert len(streamed) == len(rows)
    for row in rows:
        name = row['archive_member']
        registered = batch['selected_members'][name]
        assert registered['name'] == streamed[name]['name'] == name
        assert row['bytes'] == registered['bytes'] == streamed[name]['bytes']
        assert row['sha256'] == registered['sha256'] == streamed[name]['sha256']
    selected = [r for r in rows if r['archive_member'].startswith('rank-5/' + sid + '/')]
    assert selected == source['original_files'] == contract['original_files']
    names = [PurePosixPath(r['archive_member']).name for r in selected]
    assert len(names) == len(set(names)) == 7
    assert set(names) == {'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
                          'resources.json', 'sequence-0.sqlite', 'timings.json'}
    assert all(r['archive_member'] == 'rank-5/' + sid + '/' + n for r, n in zip(selected, names))
    assert source['database'] == contract['original_database']
    by_name = dict(zip(names, selected))
    assert by_name['sequence-0.sqlite'] == source['database']
    assert source['source_receipt']['sha256'] == contract['metadata']['source_terminal']['sha256']
    assert source['source_receipt']['bytes'] == contract['metadata']['source_terminal']['bytes']
    # Source fidelity is a prerequisite; it is never numerical qualification.
    assert terminal['numeric_execution'] is False and terminal['teacher_target_accepted'] is False
    return by_name
