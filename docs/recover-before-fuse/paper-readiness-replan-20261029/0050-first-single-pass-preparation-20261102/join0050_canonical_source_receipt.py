"""Linux-only final0050 source/collected-report join; no oracle rerun.

Canonical registered bytes are checked explicitly. Unused Mac source copies
are not claimed current, and no legacy receipt header is rewritten.
"""
from pathlib import Path
import base64
import datetime
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys

TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
CID = '226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1'
START = '2026-11-02T02:05:14.816563216Z'
CONTRACT = '9f1bc9dd5410fd44976244ad91398ccdae1cdc72b40cc831fc36e0be9c028ba4'
GRANT = '0b91f4723b38e090c0ca1250f38dd3110127ae3280486cb4633da8902d8d4d46'
SOURCE_RECEIPT = '122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'
ROOT = Path('/home/lbin/rbf-original1337-first0050-cache-numeric-20261031')
SOURCE = Path('/home/lbin/rbf-teacher1337-canonical-source-verify-only-rank1-first-20261101')
FROZEN = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')


def digest(raw):
    assert platform.system() == 'Linux' and not sys.flags.optimize
    return hashlib.sha256(raw).hexdigest()


def pinned_module(name, path, expected):
    assert digest(path.read_bytes()) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    assert {r['archive_member'] for r in original} == {'rank-1/0050/' + n for n in names}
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
                source_task=TASK, rank=1, sequence='0050', source_seven_members=7,
                whole_archive_file_members=42, selected_members=35,
                Mac_payload_currentness_verified=False, original_source_headers_unchanged=True)


def join(payload):
    assert platform.system() == 'Linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    raw_grant = base64.b64decode(payload['grant'], validate=True)
    assert digest(raw_grant) == GRANT
    grant = json.loads(raw_grant)
    raw = (SOURCE / 'stream-complete.json').read_bytes()
    assert digest(raw) == SOURCE_RECEIPT
    receipt = json.loads(raw)
    completion = json.loads(base64.b64decode(payload['source_completion'], validate=True))
    assert len(raw) == completion['saved_receipt_remote_SHA']['bytes']
    attempt = json.loads((SOURCE / 'attempt-consumed.json').read_bytes())
    assert attempt['rank'] == 1 and attempt['authorization_SHA256'] == GRANT
    assert attempt['worker_SHA256'] == grant['worker_SHA256'] and attempt['automatic_retry'] is False
    assert not (SOURCE / 'failure-preserved.json').exists()
    start = json.loads((SOURCE / 'actual-source-start.json').read_bytes())
    assert start['at'] == receipt['started_at'] and start['numeric_execution'] is False
    cp = ROOT / 'first0050-complete-cache-candidate-contract.json'
    assert digest(cp.read_bytes()) == CONTRACT
    contract = json.loads(cp.read_bytes())
    canonical = source_gates(receipt, completion, grant, contract, payload['current_registration'])
    stage = Path(payload['original_collector_stage'])
    assert stage.parent == Path('/tmp') and stage.name.startswith('rbf0050-terminal-collector-')
    inventory = pinned_module('unchanged0050_inventory', stage / 'inventory.py',
                              '8236ede3c190993b889d7fac1601e580494550608add066a2e411ae3ca842b30')
    inventory.ROOT = ROOT  # Exact original attempt relocation used by the completed collector.
    fresh = inventory.collect(stage / 'reader.py', stage / 'postcheck.py', FROZEN, CID, START)
    saved = json.loads(base64.b64decode(payload['saved_transport_proof'], validate=True))
    assert saved['saved_small_files_streamed_back_to112_SHA_passed'] is True
    assert saved['files'] == {n: {k: v[k] for k in ['bytes', 'sha256']} for n, v in fresh['files'].items()}
    assert set(payload['saved_files']) == set(saved['files'])
    for name, encoded in payload['saved_files'].items():
        body = base64.b64decode(encoded, validate=True)
        assert len(body) == saved['files'][name]['bytes'] and digest(body) == saved['files'][name]['sha256']
    docs = {key: json.loads((ROOT / item['name']).read_bytes()) for key, item in contract['metadata'].items()}
    for item in contract['metadata'].values():
        body = (ROOT / item['name']).read_bytes()
        assert len(body) == item['bytes'] and digest(body) == item['sha256']
    batch = pinned_module('unchanged0050_batch_source', ROOT / 'runtime/batch_source_admission.py',
                         'aabe028532fff7d0d05247232456c261b8e37059d3e212955827b755f9cc05a8')
    original_seven = batch.admit_batch_source(docs['source_preparation'], docs['source_terminal'], contract, ROOT)
    for name in ['plan.json', 'receipt.json']:
        assert digest((ROOT / 'sample' / name).read_bytes()) == original_seven[name]['sha256']
    v = ROOT / 'output/verification'
    report = json.loads((v / 'sequence-numeric-result.json').read_bytes())
    factor = json.loads((v / 'original-factors.json').read_bytes())
    assert fresh['numeric_report_check']['original_numeric_report_conditions_passed'] is True
    labels = report['numeric']['targets']['labels']
    assert type(labels) is int and labels > 0
    return dict(kind='original0050_explicit_canonical_source_six_numeric_factor_join_v1',
        at=datetime.datetime.now().astimezone().isoformat(), sequence='0050', seed=1337,
        source_task=TASK, events=169, labels=labels, factor_rows=3895,
        canonical_source_protocol=canonical, source_receipt_SHA256=SOURCE_RECEIPT,
        contract_SHA256=CONTRACT, original_frozen_numeric_reader_SHA256=inventory.READER,
        original_numeric_report_check=fresh['numeric_report_check'],
        original_numeric_reader_unmodified=True, original_batch_source_reader_unmodified=True,
        original_complete_source_and_storage_metadata_rechecked=True,
        original_terminal_identity=fresh['state'], collected_saved_small_files_SHA_rechecked=len(saved['files']),
        target_report_SHA256=digest((v / 'sequence-numeric-result.json').read_bytes()),
        original_factor_report=factor['factor_report'], semantic_ATOL_RTOL=[1e-8, 1e-8],
        factor_ATOL_RTOL=[1e-4, 1e-4], sequence_source_numeric_factor_join_passed=True,
        original_reports_and_source_headers_rewritten=False, Mac_payload_currentness_verified=False,
        cohort_index_update_still_requires_checked_prior=True, cohort_index_advanced=False,
        numeric_or_model_reexecuted=False, full46_accepted=False, priority_training_admitted=False,
        full_A_K_complete=False, Mac_computation=False)


if __name__ == '__main__':
    print(json.dumps(join(json.load(sys.stdin))))
