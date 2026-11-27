"""One explicit address mapping for an unchanged, fully pinned cache artifact."""
from pathlib import Path
import hashlib
import os
from urllib.parse import urlsplit, urlunsplit

CACHE = dict(task='5a76cc027970456f8e3b025dbc6d0e9b', key='cache-v2',
    size=3175128610, sha='43dc864cad46f4b85679ba9cb99e3da77321efeafe5bbbae17c2bd3d255f8a81',
    host='10.100.35.118:8081')
TARGET = '10.100.34.118:8081'


def transport_url(spec, registered):
    assert spec == CACHE, 'Only the exact original cache asset is mapped'
    assert registered['task'] == CACHE['task'] and registered['key'] == CACHE['key']
    assert registered['bytes'] == CACHE['size'] and registered['sha256'] == CACHE['sha']
    value = urlsplit(registered['url'])
    assert value.scheme == 'http' and value.netloc == CACHE['host']
    assert not value.username and not value.password and not value.query and not value.fragment
    assert value.path.startswith('/Thesis/Recover-Before-Fuse/Training/')
    assert ('.' + CACHE['task'] + '/artifacts/cache-v2/') in value.path
    assert value.path.endswith('/cache-v2.tar.gz')
    return urlunsplit((value.scheme, TARGET, value.path, '', ''))


def copy_response(response, path, size, expected_sha):
    assert type(size) is int and size > 0
    assert response.status_code == 200
    assert response.headers.get('Content-Encoding', 'identity') == 'identity'
    response.raw.decode_content = False
    digest, count = hashlib.sha256(), 0
    with Path(path).open('xb') as target:
        for block in iter(lambda: response.raw.read(4 * 1024**2), b''):
            count += len(block)
            assert count <= size, 'Archive longer than registered length'
            digest.update(block)
            target.write(block)
        target.flush()
        os.fsync(target.fileno())
    assert count == size and digest.hexdigest() == expected_sha
    assert response.raw.read(1) == b''
    return count


def download(shared, spec, path):
    if spec['task'] != CACHE['task'] and spec['key'] != CACHE['key']:
        return shared.download(spec, path)
    assert spec == CACHE
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = Task.get_task(task_id=CACHE['task'])
    task.reload()
    artifact = task.artifacts[CACHE['key']]
    before = dict(task=task.id, key=CACHE['key'], bytes=artifact.size,
                  sha256=artifact.hash, url=artifact.url, status=str(task.status))
    url = transport_url(spec, before)
    with requests.get(url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
            stream=True, allow_redirects=False, timeout=(15, 180)) as response:
        count = copy_response(response, path, artifact.size, artifact.hash)
    assert shared.sha(path) == artifact.hash
    task.reload()
    current = task.artifacts[CACHE['key']]
    after = dict(task=task.id, key=CACHE['key'], bytes=current.size,
                 sha256=current.hash, url=current.url, status=str(task.status))
    assert before == after
    return dict(task=task.id, key=CACHE['key'], bytes=count, sha256=artifact.hash,
        registered_original_url=artifact.url, explicit_transport_url=url,
        full_SHA_and_exact_EOF_passed=True, original_Task_metadata_unchanged=True,
        only_network_address_changed=True, automatic_retry=False)
