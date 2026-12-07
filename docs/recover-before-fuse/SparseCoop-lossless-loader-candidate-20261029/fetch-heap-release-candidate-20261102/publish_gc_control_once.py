"""Requires specific new-package publication authority. Never retries failures."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
BYTES = 133120
SHA = 'd97ca98d8bd645d1624e2144c044bff58dbbee4a24df98e322236a041f7fe9a7'


def validate_heap_authority(grant):
    assert grant['scope']=='SparseCoop_original64_batch_heap_fetch_control_once'
    assert grant['human_approved'] is True and grant['publication_once'] is True and grant['CPU_GC_worker_control_once'] is True
    assert grant['CPU_heap_fetch_control_once'] is True
    assert type(grant['maximum_CPU_control_attempts']) is int and grant['maximum_CPU_control_attempts']==1
    assert grant['automatic_retry'] is False and grant['new_native_model_retry_authorized'] is False and grant['full_training_authorized'] is False
    assert grant['package_sha256']=='d97ca98d8bd645d1624e2144c044bff58dbbee4a24df98e322236a041f7fe9a7' and grant['package_bytes']==133120 and grant['destination']=='http://10.100.34.118:8081'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--explicit-package-publication-approved', action='store_true')
    args = ap.parse_args()
    if not args.explicit_package_publication_approved or __import__('sys').flags.optimize:
        raise RuntimeError('explicit publication authority and enabled assertions required')
    grant=json.loads((HERE/'specific-gc-control-authorization.json').read_bytes())
    assert grant['human_approved'] is True and grant['package_sha256']=='d97ca98d8bd645d1624e2144c044bff58dbbee4a24df98e322236a041f7fe9a7' and grant['package_bytes']==133120
    assert grant['destination']=='http://10.100.34.118:8081' and grant['publication_once'] is True and grant['CPU_GC_worker_control_once'] is True
    validate_heap_authority(grant)
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    record = HERE / 'gc-publication-once.json'
    path = HERE / 'gc-worker-pipeline-candidate.tar'
    raw = path.read_bytes()
    assert len(raw) == BYTES and hashlib.sha256(raw).hexdigest() == SHA
    with (HERE / 'gc-publication-once.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not record.exists(), 'inspect preserved prior attempt; no automatic retry'
        state = {'started_at': datetime.datetime.now().astimezone().isoformat(),
                 'stage': 'create_requested', 'task_id': None, 'bytes': BYTES,
                 'sha256': SHA, 'full_SHA_readback_passed': False, 'numeric_task_started': False}
        def save():
            record.write_text(json.dumps(state, indent=2) + '\n')
        save()
        try:
            task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                task_name='SparseCoop original64 heap-fetch control source publication once 20261102',
                task_type=Task.TaskTypes.data_processing)
            state['task_id'] = task.id; save()
            task.output_uri = 'http://10.100.34.118:8081'
            task.mark_started()
            task.upload_artifact('gc-worker-pipeline-candidate', artifact_object=str(path), wait_on_upload=True, retries=0)
            task.reload()
            a = task.artifacts['gc-worker-pipeline-candidate']
            assert a.size == BYTES and a.hash == SHA
            u = urlsplit(a.url)
            assert u.scheme == 'http' and u.hostname == '10.100.34.118' and u.port == 8081
            state.update(stage='uploaded_readback_pending', url=a.url); save()
            h = hashlib.sha256(); count = 0
            with requests.get(a.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                              stream=True, allow_redirects=False, timeout=(15, 120)) as response:
                response.raise_for_status(); response.raw.decode_content = False
                for block in iter(lambda: response.raw.read(1024 ** 2), b''):
                    count += len(block); h.update(block)
            assert count == BYTES and h.hexdigest() == SHA
            task.mark_completed()
            task.reload(); assert str(task.status) == 'completed'
            state.update(stage='completed', full_SHA_readback_passed=True,
                         finished_at=datetime.datetime.now().astimezone().isoformat())
            save(); print(json.dumps(state))
        except BaseException as exc:
            state.update(stage='error_preserve_same_attempt', error=repr(exc)); save()
            raise


if __name__ == '__main__':
    main()
