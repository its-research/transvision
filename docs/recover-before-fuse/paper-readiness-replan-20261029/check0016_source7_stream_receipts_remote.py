"""Validate frozen source-stream receipts on Linux; not a full numeric join.

This checker does not perform a source transfer or hash source payloads. A real
run requires the separately approved stream to have completed, current Mac file
identities from the transport controller, and every recorded exit result.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform

PREP = Path('/home/lbin/rbf-original1337-first0016-cache-numeric-20261030/source_preparation.json')
PREP_SHA = 'd516a5176da8a1a8425a0ab93206e3f62c5276eec4c2092fc2d54682a4feacc6'
HELPER_SHA = '93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'


def validate_source_stream_receipts(expected, grant, started, complete, exits, current_stat):
    assert len(expected) == 7 and len({x['path'] for x in expected}) == 7
    assert sum(x['bytes'] for x in expected) == 9134089392
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant.get('fixture', False) is False
    assert grant['scope'] == '0016_original7_Mac_to112_stream_SHA_once'
    assert grant['destination'] == 'lbin@10.100.35.112' and grant['files'] == expected
    assert type(grant['execution_count']) is int and grant['execution_count'] == 1
    assert grant['automatic_retry'] is False and grant['source_data_transfer_authorized'] is True
    assert grant['no_remote_payload_storage'] is True and grant['remote_helper_SHA256'] == HELPER_SHA
    state = started['successful_original_container']
    assert state['Status'] == 'exited' and state['ExitCode'] == 0 and state['Running'] is False
    assert state['StartedAt'] == '2026-10-31T08:04:43.173268483Z'
    assert state['FinishedAt'] == '2026-10-31T14:47:55.788306193Z'
    assert started['source_files'] == expected
    identities = started['source_identities']
    assert set(identities) == set(current_stat) == {x['path'] for x in expected}
    for item in expected:
        before = identities[item['path']]
        assert isinstance(before, list) and len(before) == 5 and all(type(v) is int for v in before)
        assert before[2] == item['bytes'] and current_stat[item['path']] == before
    assert complete['all7_full_source_SHA_passed_on112'] is True
    assert complete['Mac_source_SHA_computation'] is False and complete['remote_payload_stored'] is False
    assert complete['source_deleted'] is False and complete['automatic_retry'] is False
    assert complete['original_six_oracles_and_final_collector_still_required'] is True
    assert complete['full46_accepted'] is False
    assert len(complete['records']) == len(exits) == 7
    for item, record, exit_record in zip(expected, complete['records'], exits):
        assert record['source'] == item
        assert type(exit_record['exit_code']) is int and exit_record['exit_code'] == 0
        value = record['remote_readback']
        assert value == json.loads(exit_record['stdout'])
        assert set(value) == {'bytes', 'sha256', 'exact_EOF', 'source_payload_stored', 'model_or_oracle_executed'}
        assert type(value['bytes']) is int and value['bytes'] == item['bytes']
        assert value['sha256'] == item['sha256'] and value['exact_EOF'] is True
        assert value['source_payload_stored'] is False and value['model_or_oracle_executed'] is False
    return dict(sequence='0016', seed=1337, original7_stream_receipts_consistent=True,
                recorded_remote_verified_source_bytes=9134089392,
                source_payload_rehashed_by_this_checker=False,
                current_Mac_identities_match_recorded_stream_start=True,
                final_numeric_output_archive_and_source_join_still_required=True,
                full_source_target_factor_acceptance=False, full46_accepted=False,
                priority_training_admitted=False)


if __name__ == '__main__':
    assert platform.system() == 'Linux', 'Remote Linux only'
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt-bundle', type=Path, required=True)
    args = parser.parse_args()
    raw = PREP.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PREP_SHA
    prep = json.loads(raw)
    assert prep['sequence'] == '0016' and prep['seed'] == 1337
    p = json.loads(args.receipt_bundle.read_bytes())
    print(json.dumps(validate_source_stream_receipts(
        prep['original_files'], p['grant'], p['started'], p['complete'], p['exits'], p['current_stat'])))
