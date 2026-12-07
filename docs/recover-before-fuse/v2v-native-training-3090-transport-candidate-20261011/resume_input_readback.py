"""Resume only after the prior readback process is authoritatively terminal.

Read-only remote access; preserve partials and failed bytes. This does not create,
alter, restart, or enqueue a ClearML experiment. No credentials are persisted.
"""
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT.parent / 'v2v-native-training-3090-deployment-20261011/registered-input-transport-audit.json'
CACHE = Path('/private/tmp/rbf-3090-native-input-route-readback')


def read_one(registration, candidate, token):
    import requests
    from clearml import Task
    owner = Task.get_task(task_id=registration['task'])
    asset = owner.artifacts['input-bundle']
    assert str(owner.status) == 'completed'
    assert asset.url == registration['registered_url']
    assert asset.hash == registration['sha256'] and asset.size == registration['size']
    path = CACHE / (asset.hash + '.partial')
    offset = path.stat().st_size if path.exists() else 0
    assert offset <= asset.size
    result = dict(input_owner=owner.id, candidate_url=candidate, local_cache=str(path),
                  initial_offset=offset, observer='local Mac; not 3090', registered_bytes_match=False)
    started = last_report = time.monotonic()
    try:
        if offset < asset.size:
            headers = {'Authorization': 'Bearer ' + token}
            if offset:
                headers['Range'] = f'bytes={offset}-'
            with requests.get(candidate, headers=headers, stream=True,
                              timeout=(10, 30), allow_redirects=False) as response:
                if offset:
                    assert response.status_code == 206
                    assert response.headers.get('Content-Range') == f'bytes {offset}-{asset.size-1}/{asset.size}'
                else:
                    assert response.status_code == 200
                with path.open('ab' if offset else 'xb') as stream:
                    for block in response.iter_content(1024**2):
                        assert offset + len(block) <= asset.size
                        stream.write(block)
                        offset += len(block)
                        if time.monotonic() - last_report > 60:
                            stream.flush()
                            print(json.dumps(dict(input_owner=owner.id, bytes=offset, total=asset.size)), flush=True)
                            last_report = time.monotonic()
                        if time.monotonic() - started > 1200:
                            raise TimeoutError('partial preserved at 20 minute window')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                h.update(block)
        result.update(bytes=path.stat().st_size, sha256=h.hexdigest(),
                      registered_bytes_match=path.stat().st_size == asset.size and h.hexdigest() == asset.hash)
    except Exception as error:
        result.update(bytes=path.stat().st_size if path.exists() else 0,
                      error_type=type(error).__name__, error=str(error))
    result['elapsed_seconds'] = time.monotonic() - started
    print(json.dumps(result), flush=True)
    return result


def main():
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit
    CACHE.mkdir(exist_ok=True)
    with (CACHE / 'readback.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = json.loads(AUDIT.read_text())
        # The original inline reader must have written its terminal outcomes.
        prior = audit['resumable_full_byte_verification']
        assert len(prior) == len(audit['inputs']) == 3
        candidates = {r['input_owner']: r['candidate_url'] for r in prior}
        for spec in audit['inputs']:
            old, new = urlsplit(spec['registered_url']), urlsplit(candidates[spec['task']])
            assert old.scheme == new.scheme == 'http'
            assert old.netloc == '10.100.35.118:8081' and new.netloc == '10.100.34.118:8081'
            assert old.path == new.path and old.query == new.query and not old.fragment and not new.fragment
        token = Session().token
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda spec: read_one(spec, candidates[spec['task']], token), audit['inputs']))
        audit.setdefault('prior_resumable_readback_attempts', []).append(prior)
        audit['resumable_full_byte_verification'] = results
        audit['updated_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        temporary = AUDIT.with_suffix('.tmp')
        temporary.write_text(json.dumps(audit, indent=2) + '\n')
        temporary.replace(AUDIT)


if __name__ == '__main__':
    main()
