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
BYTES = 81920
SHA = '79ddc2c71627f0de1e734fc382806bc541e13db9f07817d4d10e980a974fa291'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--explicit-package-publication-approved', action='store_true')
    args = ap.parse_args()
    if not args.explicit_package_publication_approved or __import__('sys').flags.optimize:
        raise RuntimeError('explicit publication authority and enabled assertions required')
    grant_path=HERE/'specific-new-publication-and-model-once-authorization.json'
    if not grant_path.is_file():raise RuntimeError('new native source-package publication authority not recorded')
    grant=json.loads(grant_path.read_bytes())
    assert grant['human_approved'] is True and grant['package_sha256']==SHA and grant['package_bytes']==BYTES
    assert grant['destination']=='http://10.100.34.118:8081' and grant['publication_once'] is True
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    record = HERE / 'native-publication-once.json'
    path = HERE / 'frozen-native-transport-candidate.tar'
    raw = path.read_bytes()
    assert len(raw) == BYTES and hashlib.sha256(raw).hexdigest() == SHA
    with (HERE / 'native-publication-once.lock').open('a') as lock:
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
                task_name='SparseCoop zero-copy native memory attribution candidate publication once 20261030',
                task_type=Task.TaskTypes.data_processing)
            state['task_id'] = task.id; save()
            task.output_uri = 'http://10.100.34.118:8081'
            task.mark_started()
            task.upload_artifact('frozen-native-transport-candidate', artifact_object=str(path), wait_on_upload=True)
            task.reload()
            a = task.artifacts['frozen-native-transport-candidate']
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
