"""Linux-only0025 source stream receipt consistency; not a final acceptance proof."""
import platform
import json
import hashlib
from pathlib import Path

PREP = Path('/home/lbin/rbf-original1337-first0025-cache-numeric-20261030/source_preparation.json')
PREP_SHA = 'c41d5c2453ed7f4250484b9a51e91d36da9644d959e524800b3bd980e7e0ccee'
HELPER_SHA = '93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547'


def validate_source_stream_receipts(expected, grant, started, complete, exits, current_stat, inventory):
    assert platform.system() == 'Linux', 'Receipt checks must execute on remote Linux'
    assert len(expected) == 7 and sum(x['bytes'] for x in expected) == 10246055314
    paths = [x['path'] for x in expected]
    assert len(set(paths)) == 7
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope'] == '0025_original7_Mac_to112_stream_SHA_once'
    assert grant['destination'] == 'lbin@10.100.35.112' and grant['files'] == expected
    assert type(grant['execution_count']) is int and grant['execution_count'] == 1
    assert grant['automatic_retry'] is False
    assert grant['source_data_transfer_authorized'] is True and grant['no_remote_payload_storage'] is True
    assert grant['remote_helper_SHA256'] == HELPER_SHA
    assert started['source_files'] == expected and started['Mac_numeric_or_SHA_work'] is False
    before = started['source_identities']
    assert set(before) == set(current_stat) == set(paths) and before == current_stat
    for item in expected:
        value = before[item['path']]
        assert len(value) == 5 and all(type(x) is int for x in value)
        assert value[2] == item['bytes']
    observed = started['successful_original_container']
    assert observed['source_preparation_SHA_passed'] is True and observed['helper_SHA_passed'] is True
    assert observed['CID'] == inventory['container_identity']['Id']
    state = inventory['state']
    assert observed['state'] == state
    assert state['Status'] == 'exited' and state['Running'] is False and state['ExitCode'] == 0
    assert state['OOMKilled'] is False and state['Dead'] is False and state['Restarting'] is False
    assert state['StartedAt'] != '0001-01-01T00:00:00Z' and state['FinishedAt'] != '0001-01-01T00:00:00Z'
    assert inventory['contract_sha256'] == 'bb611d9ab94746271b002ddfda15753c18d3fbb6d900a0ac66971255a2fe7eeb'
    assert inventory['stage_manifest_sha256'] == 'd1aa9cd3c73f335d5ad41550deac9aa3363c8b4c02c7e282a702057d4a7d65ba'
    assert inventory['numeric_report_check']['sequence'] == '0025'
    assert inventory['numeric_report_check']['original_numeric_report_conditions_passed'] is True
    assert complete['all7_full_source_SHA_passed_on112'] is True
    assert complete['Mac_source_SHA_computation'] is False and complete['remote_payload_stored'] is False
    assert complete['source_deleted'] is False and complete['automatic_retry'] is False
    assert complete['final_source_target_factor_join_still_required'] is True
    assert complete['full46_accepted'] is False
    assert len(exits) == len(complete['records']) == 7
    for item, result, record in zip(expected, exits, complete['records']):
        assert result['exit_code'] == 0
        value = json.loads(result['stdout'])
        assert value == record['remote_readback'] and record['source'] == item
        assert value['bytes'] == item['bytes'] and value['sha256'] == item['sha256']
        assert value['exact_EOF'] is True and value['source_payload_stored'] is False
        assert value['model_or_oracle_executed'] is False
    return dict(sequence='0025', source7_stream_receipts_consistent=True,
                original7_current_stat_matches_stream_start=True, receipt_checks_executed_on112=True,
                final_source_target_factor_join_still_required=True, full46_accepted=False,
                full_scoped_acceptance=False, priority_training_admitted=False,
                numeric_or_model_reexecuted=False, Mac_numeric_or_SHA_work=False)


def read_expected_files():
    assert platform.system() == 'Linux'
    raw = PREP.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PREP_SHA
    prep = json.loads(raw)
    assert prep['sequence'] == '0025' and prep['seed'] == 1337
    return prep['original_files']
