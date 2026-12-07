"""Read terminal artifacts completely; do not infer full replay acceptance."""
import datetime
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_case_byte_join(plan, numeric, archived_json, members, expected):
    """Join every numerical case to the exact rank receipt and archived bytes."""
    assert numeric['seed'] == plan['seed'] == 1337
    assert numeric['split'] == 'official_test'
    for field in ('scientific_acceptance', 'raw_feature_or_parent_support_independent_acceptance',
                  'branch_state_accepted', 'full_cohort_forward_accepted'):
        assert numeric[field] is False
    for field in ('max_absolute_logit_error', 'max_absolute_log_probability_error'):
        value = numeric[field]
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
        assert math.isfinite(value) and value >= 0
    numeric_cases = {}
    for case in numeric['cases']:
        key = (case['sequence_id'], case['delay_us'])
        assert key not in numeric_cases
        numeric_cases[key] = case
    assert set(numeric_cases) == set(expected)
    required_pins = {}
    actual = {}
    gpu_uuids = set()
    for rank in range(4):
        receipt_name = f'rank-{rank}/receipt.json'
        receipt = archived_json[receipt_name]
        assert receipt['completed'] is True and receipt['rank'] == rank
        assert receipt['seed'] == 1337 and receipt['split'] == 'official_test'
        assert receipt['checkpoint_sha256'] == plan['checkpoint_sha256']
        assert receipt['branch_state_executed'] is False
        assert receipt['full_cohort_forward_accepted'] is False
        assert receipt['TF32_matmul'] is receipt['TF32_cudnn'] is False
        assert plan['hardware_contract']['native_architecture'] in receipt['native_architectures']
        gpu = receipt['GPU_uuid']
        assert gpu in plan['expected_GPU_UUIDs'] and gpu not in gpu_uuids
        gpu_uuids.add(gpu)
        assigned = sorted(plan['sequences'])[rank::4]
        assert receipt['assigned_sequences'] == assigned
        assert len(receipt['cases']) == len(assigned) * 3
        required_pins[receipt_name] = members[receipt_name]['sha256']
        for case in receipt['cases']:
            key = (case['sequence_id'], case['delay_us'])
            assert key in expected and key not in actual and key[0] in assigned
            actual[key] = [(e['event_id'], e['decision_us']) for e in case['events']]
            assert actual[key] == expected[key]
            assert type(case['rows']) is int and case['rows'] >= 0
            assert all(type(e['new_rows']) is int and e['new_rows'] >= 0 for e in case['events'])
            assert sum(e['new_rows'] for e in case['events']) == case['rows']
            reported = numeric_cases[key]
            assert reported['rank'] == rank and reported['rows'] == case['rows']
            for kind, report_field in (('inputs', 'inputs_sha256'), ('scores', 'scores_sha256')):
                name = case[kind]['path']
                assert name not in ('', '.', '..') and Path(name).name == name
                member = f'rank-{rank}/{name}'
                assert member not in required_pins
                pin = case[kind]['sha256']
                assert reported[report_field] == pin == members[member]['sha256']
                required_pins[member] = pin
        assert sum(c['rows'] for c in receipt['cases']) > 0
    assert actual == expected and gpu_uuids == set(plan['expected_GPU_UUIDs'])
    actual_pins = {}
    for path, pin in numeric['input_sha256'].items():
        if '/rank-' in path:
            member = 'rank-' + path.split('/rank-', 1)[1]
            assert member not in actual_pins
            actual_pins[member] = pin
    assert actual_pins == required_pins
    assert sum(c['rows'] for c in numeric_cases.values()) == numeric['rows']
    return dict(cases=len(actual), rank_receipts=4, rank_input_pins=len(required_pins),
                report_receipt_archive_join_passed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submission', type=Path, required=True)
    args = parser.parse_args()
    submission = json.loads(args.submission.read_text())
    task = Task.get_task(task_id=submission['task_id'])
    assert str(task.status) in ('completed', 'failed', 'stopped'), 'Running tasks are preserved'
    recipe = json.loads(task.get_parameters()['General/recipe'])
    assert recipe == submission['recipe']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == recipe['bootstrap_sha256']
    assert task.artifacts['qualification-plan'].hash == recipe['qualification_plan']['sha256']
    root = Path('/Volumes/Data/test/recover-before-fuse/V2V-ubuntu26-2-complete-scorer-terminal-20261021') / task.id
    root.mkdir(parents=True, exist_ok=True)
    rows = {}
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        for key in ('qualification-outputs', 'qualification-receipt',
                    'independent-complete-scorer-result', 'qualification-failure'):
            if key not in task.artifacts:
                continue
            item = task.artifacts[key]
            parsed = urlsplit(item.url)
            assert parsed.scheme == 'http' and parsed.netloc in ('10.100.34.118:8081', '10.100.35.118:8081')
            path = root / (key + ('.tar.gz' if key == 'qualification-outputs' else '.json'))
            if not path.exists():
                partial = path.with_name(path.name + '.partial')
                with http.get(item.url, headers={'Accept-Encoding': 'identity'}, stream=True,
                              timeout=(15, 120), allow_redirects=False) as response:
                    response.raise_for_status()
                    assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
                    size = 0
                    with partial.open('xb') as output:
                        for block in response.iter_content(1024**2):
                            size += len(block); assert size <= item.size
                            output.write(block)
                assert partial.stat().st_size == item.size and sha(partial) == item.hash
                partial.rename(path)
            assert path.stat().st_size == item.size and sha(path) == item.hash
            rows[key] = dict(path=str(path), bytes=item.size, sha256=item.hash)
    assert 'qualification-outputs' in rows
    members = {}
    archived_json = {}
    with tarfile.open(rows['qualification-outputs']['path'], 'r|gz') as archive:
        for member in archive:
            assert member.isfile() and member.name not in members
            assert not member.name.startswith('/') and '..' not in Path(member.name).parts
            h = hashlib.sha256(); size = 0
            capture = member.name == "plan.json" or (member.name.startswith("rank-") and member.name.endswith("/receipt.json"))
            chunks = []
            with archive.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    h.update(block); size += len(block)
                    if capture: chunks.append(block)
            assert size == member.size
            members[member.name] = dict(bytes=size, sha256=h.hexdigest())
            if capture: archived_json[member.name] = json.loads(b''.join(chunks))
    assert members['plan.json'] == recipe['qualification_plan']
    passed = False
    case_byte_join = None
    if str(task.status) == 'completed':
        assert set(rows) == {'qualification-outputs', 'qualification-receipt', 'independent-complete-scorer-result'}
        for key, name in [('qualification-receipt', 'entry-report.json'),
                          ('independent-complete-scorer-result', 'independent-complete-scorer-result.json')]:
            assert members[name]['sha256'] == rows[key]['sha256']
        receipt = json.loads(Path(rows['qualification-receipt']['path']).read_text())
        numeric = json.loads(Path(rows['independent-complete-scorer-result']['path']).read_text())
        assert receipt['task_id'] == task.id and receipt['completed'] is True
        if 'runtime_dependencies' in recipe:
            witness=receipt['dependency_admission']
            assert witness['versions']==recipe['dependency_pins']
            assert witness['actual_import_sha256']==recipe['dependency_import_sha256']
            assert witness['offline_wheel_SHA_verified'] and witness['pip_interpreter_matches_worker']
            assert witness['CUDA_available'] is True and witness['CUDA_devices']==4
            assert len(receipt['sealed_scoring_imports'])==9
        assert receipt['independent_result_sha256'] == rows['independent-complete-scorer-result']['sha256']
        assert numeric['complete_schedule_events'] == 5979 and numeric['sequences'] == 9 and numeric['delays'] == 3
        assert numeric['atol'] == numeric['rtol'] == 1e-4 and numeric['Torch_imported'] is False
        assert numeric['actual_CUDA_cache_scorer_complete_schedule_numeric_pass'] is True
        assert not numeric['branch_state_accepted'] and not numeric['full_cohort_forward_accepted']
        assert numeric['reference_sha256'] == 'cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4'
        cases = numeric['cases']
        assert len(cases) == 27 and len({(r['sequence_id'], r['delay_us']) for r in cases}) == 27
        sequences = {r['sequence_id'] for r in cases}
        assert len(sequences) == 9
        assert {(r['sequence_id'], r['delay_us']) for r in cases} == {
            (sequence, delay) for sequence in sequences for delay in (0, 100000, 200000)}
        assert all(sum(r['rows'] for r in cases if r['rank'] == rank) > 0 for rank in range(4))
        assert sum(r['rows'] for r in cases) == numeric['rows']
        for path, pin in numeric['input_sha256'].items():
            if '/rank-' in path:
                member = 'rank-' + path.split('/rank-', 1)[1]
                assert members[member]['sha256'] == pin
        assert sha(HERE / 'verify_complete_cache_CUDA.py') == archived_json['plan.json']['payload_members']['verify_cache_scores.py']['sha256']
        from verify_complete_cache_CUDA import expected_events
        expected = expected_events(archived_json['plan.json'])
        actual = {}
        for rank in range(4):
            rank_receipt = archived_json[f'rank-{rank}/receipt.json']
            assert rank_receipt['completed'] is True and rank_receipt['rank'] == rank
            for case in rank_receipt['cases']:
                key = (case['sequence_id'], case['delay_us'])
                assert key not in actual and key in expected
                actual[key] = [(e['event_id'], e['decision_us']) for e in case['events']]
        assert actual == expected
        case_byte_join = verify_case_byte_join(archived_json['plan.json'], numeric,
                                              archived_json, members, expected)
        passed = True
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  task_id=task.id, status=str(task.status), artifacts=rows, archive_members=members,
                  all_registered_artifact_bytes_read_back=True,
                  actual_CUDA_cache_scorer_complete_schedule_numeric_pass=passed,
                  case_byte_join=case_byte_join,
                  full_cohort_forward_accepted=False, branch_state_accepted=False,
                  scientific_acceptance=False, automatic_retry_allowed=False)
    (HERE / ('A100-complete-scorer-terminal-readback-' + task.id + '.json')).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'archive_members'}))


if __name__ == '__main__':
    main()
