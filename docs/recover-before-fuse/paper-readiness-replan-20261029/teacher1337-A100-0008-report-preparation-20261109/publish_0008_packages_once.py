"""Explicitly authorized two-package publication and complete HTTP readback."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import sys

API = 'http://10.100.35.118:8008'
DEST = 'http://10.100.34.118:8081'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def validate(grant, plan, plan_sha):
    assert grant['approved'] is True
    assert grant['scope'] == 'teacher1337-0008-original-and-optimized-packages-publication-once'
    assert grant['actual_human_reply'].strip()
    assert grant['plan_sha256'] == plan_sha
    assert grant['destination'] == DEST and grant['API'] == API
    assert type(grant['attempts']) is int and grant['attempts'] == 1
    assert grant['automatic_retry'] is False
    assert len(plan['assets']) == 2
    assert {a['key'] for a in plan['assets']} == {'original0008-payload', 'optimized0008-overlay'}
    assert plan['sequence'] == '0008' and plan['seed'] == 1337
    assert all(a['all_members_full_SHA_readback'] is True for a in plan['assets'])


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--authorization', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    assert sha(a.plan) == a.plan_sha256
    plan = json.loads(a.plan.read_bytes())
    grant = json.loads(a.authorization.read_bytes())
    validate(grant, plan, a.plan_sha256)
    for pin in plan['assets']:
        source = Path(pin['path']).absolute()
        assert not any(x.is_symlink() for x in (source, *source.parents))
        assert source.stat().st_size == pin['bytes'] and sha(source) == pin['sha256']
    a.output.mkdir(exist_ok=False)
    def save(name, value):
        with (a.output / name).open('x') as f:
            json.dump(value, f, indent=2)
    save('started.json', dict(at=datetime.datetime.now().astimezone().isoformat(), grant=grant))
    os.environ['CLEARML_API_HOST'] = API
    os.environ['CLEARML_FILES_HOST'] = DEST
    from clearml import Task
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit
    import requests
    task = None
    try:
        task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
            task_name='teacher1337 original0008 and qualified ordered overlay publication once',
            task_type=Task.TaskTypes.data_processing, detect_repository=False, packages=False)
        save('Task.json', dict(task_id=task.id))
        task.output_uri = DEST
        task.mark_started()
        receipts = []
        for pin in plan['assets']:
            assert task.upload_artifact(pin['key'], artifact_object=pin['path'],
                delete_after_upload=False, wait_on_upload=True, retries=0)
            task.reload()
            artifact = task.artifacts[pin['key']]
            assert artifact.size == pin['bytes'] and artifact.hash == pin['sha256']
            u = urlsplit(artifact.url)
            assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
            h = hashlib.sha256(); size = 0
            with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                    stream=True, allow_redirects=False, timeout=(15, 180)) as response:
                assert response.status_code == 200
                assert response.headers.get('Content-Encoding', 'identity') == 'identity'
                response.raw.decode_content = False
                for block in iter(lambda: response.raw.read(4 * 1024**2), b''):
                    size += len(block); assert size <= pin['bytes']; h.update(block)
            assert size == pin['bytes'] and h.hexdigest() == pin['sha256']
            assert sha(pin['path']) == pin['sha256']
            receipt = dict(key=pin['key'], bytes=size, sha256=h.hexdigest(), url=artifact.url,
                complete_HTTP_readback=True, source_preserved=True)
            receipts.append(receipt)
            save(pin['key'] + '-readback.json', receipt)
        task.mark_completed(); task.reload()
        assert str(task.status) == 'completed'
        save('complete.json', dict(task_id=task.id, assets=receipts,
            numerical_task_started=False, automatic_retry=False))
    except BaseException as error:
        save('failure.json', dict(type=type(error).__name__, message=str(error),
            task_id=task.id if task else None, automatic_retry=False))
        if task:
            task.mark_failed(status_reason='Publication failed; preserve evidence; no automatic retry')
        raise


if __name__ == '__main__':
    main()
