"""Fail closed until full 112-reference readbacks and four-GPU integration pass.

Does not create, enqueue, stop, or edit any task. Resource admission must be
refreshed separately immediately before submission.
"""
import hashlib
import json
from pathlib import Path

EXTERNAL = Path('/Volumes/Data/test/recover-before-fuse')
TASKS = {
    'projection': '85a82005271a4faeb2f01a9346736c42',
    'combined': 'd3c4da00634f4d6089fd21d26f779b0a',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def check():
    evidence = {}
    for name, task_id in TASKS.items():
        directory = EXTERNAL / 'a100-reference-terminal-readback-20261020' / f'{name}-complete-readback'
        parity = json.loads((directory / 'independent-parity.json').read_text())
        receipt = json.loads((directory / 'download-receipt.json').read_text())
        assert receipt['task'] == task_id and receipt['status'] == 'completed'
        assert receipt['independent_stored_output_readback_passed'] is True and receipt['finished_at']
        assert receipt['verifier_sha256'] == sha(Path(__file__).resolve().parent.parent / 'verify_downloaded_reference_parity.py')
        assert parity['reference_plain_sha256'] == 'd3f1ce276cdfa5f188ba58725b18eb93817ed4e322db46c558e47510fdb8eb5d'
        for artifact, registered in receipt['registered_artifacts'].items():
            assert receipt['downloads'][artifact]['sha256'] == registered['hash']
            assert receipt['downloads'][artifact]['bytes'] == registered['content_size']
        assert parity['independent_stored_output_readback_passed'] is True
        assert parity['events'] == 452 and parity['prediction_and_full_audit_bytes_equal'] is True
        assert parity['original_baseline_qualified_events'] == 314
        assert parity['user_designated_reference_remaining_events'] == 138
        assert parity['full_scientific_acceptance'] is False
        database = directory / 'candidate.sqlite'
        assert not any(Path(str(database) + suffix).exists() for suffix in ('-journal', '-wal', '-shm'))
        assert sha(database) == parity['database_sha256'] == receipt['registered_artifacts']['candidate.sqlite']['hash']
        evidence[name] = {'task_id': task_id, 'parity_sha256': sha(directory / 'independent-parity.json'), 'database_sha256': parity['database_sha256']}
    directory = EXTERNAL / 'four-gpu-integration-20261020-readback'
    report = json.loads((directory / 'independent-prefix-verification.json').read_text())
    receipt = json.loads((directory / 'download-receipt.json').read_text())
    assert receipt['task_id'] == 'cd4853a74c57448a98ccf72c0a7c4b07' and receipt['full_byte_readback_complete'] is True
    assert report['four_GPU_prefix_factor_parity'] is True
    assert len(report['ranks']) == 4 and {r['rank'] for r in report['ranks']} == set(range(4))
    assert all(r['events'] == 6 and r['factor_rows'] > 0 for r in report['ranks'])
    assert report['atol'] == report['rtol'] == 1e-4
    assert report['full_replay_accepted'] is False and report['full_scientific_acceptance'] is False
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name in ['receipt', *[f'replay-rank{i}' for i in range(4)]]:
        assert sha(directory / name) == manifest[name]['hash']
    evidence['four_GPU_integration'] = {'report_sha256': sha(directory / 'independent-prefix-verification.json')}
    return {'output_gates_passed': True, 'evidence': evidence, 'fresh_resource_admission_required': True, 'full_replay_submitted': False, 'full_scientific_acceptance': False}


if __name__ == '__main__':
    print(json.dumps(check(), indent=2))
