"""Run in admitted remote ClearML Python, never on Mac. Small report only."""
import argparse
import hashlib
import json
from pathlib import Path


def validate_report(report, task_id):
    assert report['task_id'] == task_id
    assert report['authorized_scope'] == 'ubuntu26-2_readonly_storage_capacity_once'
    assert report['required_free_bytes_before_transfer'] == 115233586261
    assert type(report['available_bytes']) is int and report['available_bytes'] >= 0
    assert report['byte_capacity_passed'] is (report['available_bytes'] >= 115233586261)
    assert report['byte_capacity_only'] is True
    assert report['full_environment_or_physical_GPU_admitted'] is False
    assert report['numerical_acceptance'] is False and report['source_bytes_verified'] is False
    assert report['signals_sent'] == 0 and report['task_submitted'] is False
    assert report['resource_limits_changed'] is False


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--submission', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    import platform
    assert platform.system() == 'Linux', 'SHA collection belongs on remote Linux'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    submission = json.loads(args.submission.read_bytes())
    task = Task.get_task(task_id=submission['task_id'])
    task.reload()
    assert str(task.status) == 'completed', 'Inspect terminal failure; never retry automatically'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == submission['script_SHA256']
    artifact = task.artifacts['readonly-byte-capacity']
    assert artifact.url.startswith('http://10.100.34.118:8081/')
    assert 0 < artifact.size <= 262144
    session = Session()
    with requests.get(artifact.url, headers=session.add_auth_headers({'Accept-Encoding': 'identity'}),
                      allow_redirects=False, timeout=(15, 45), stream=True) as response:
        assert response.status_code == 200
        response.raw.decode_content = False
        raw = response.raw.read(262145)
    assert len(raw) == artifact.size
    assert hashlib.sha256(raw).hexdigest() == artifact.hash
    report = json.loads(raw)
    validate_report(report, task.id)
    task.reload()
    assert task.artifacts['readonly-byte-capacity'].hash == artifact.hash
    args.output.mkdir(exist_ok=False)
    (args.output / 'registered-artifact.json').write_bytes(raw)
    proof = dict(task_id=task.id, artifact_SHA256=artifact.hash, artifact_bytes=len(raw),
                 full_SHA_readback_on_remote=True, report=report,
                 new_experiment_admitted=False, model_or_numeric_acceptance=False)
    (args.output / 'remote-readback-proof.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))
