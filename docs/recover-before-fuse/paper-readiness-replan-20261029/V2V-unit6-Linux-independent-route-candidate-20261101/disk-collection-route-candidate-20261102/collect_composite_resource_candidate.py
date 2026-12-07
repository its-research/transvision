"""Read-only collector candidate. No Task creation, enqueue or execution grant.

Run only on the qualified Linux controller. The caller supplies the actual
approved supplement submission; old probe records are never rewritten.
"""
from pathlib import Path
import datetime
import hashlib
import json
import urllib.parse

from composite_resource_source_gate_candidate import validate, SUPPLEMENT_SHA

FILES = '10.100.34.118:8081'
API = 'http://10.100.35.118:8008'


def read_artifact(artifact, session, get):
    size, digest = artifact.size, artifact.hash
    assert type(size) is int and 0 < size <= 2 * 1024**2
    assert isinstance(digest, str) and len(digest) == 64
    assert all(c in '0123456789abcdef' for c in digest)
    url = artifact.url.replace('10.100.35.118:8081', FILES)
    parsed = urllib.parse.urlsplit(url)
    assert parsed.scheme == 'http' and parsed.netloc == FILES
    assert not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
    headers = session.add_auth_headers({'Accept-Encoding': 'identity'})
    with get(url, headers=headers, stream=True, allow_redirects=False, timeout=(15, 60)) as response:
        assert response.status_code == 200, 'No redirects or partial/error responses accepted'
        assert response.headers.get('Content-Encoding', 'identity').lower() == 'identity'
        response.raw.decode_content = False
        # One extra byte proves precise EOF and bounds allocation before parsing.
        raw = response.raw.read(size + 1)
        assert len(raw) == size and not response.raw.read(1)
    assert hashlib.sha256(raw).hexdigest() == digest
    return raw


def collect(*, submission, original_probe, original_collector, manifest, output):
    import sys
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    assert Session.get_api_server_host() == API
    assert Session.get_files_server_host() == 'http://' + FILES
    assert submission['source_sha256'] == SUPPLEMENT_SHA
    assert submission['stage'] == 'full-input-supplement-and-original-resource-probe'
    assert submission['automatic_retry'] is False
    output = Path(output).absolute()
    assert not output.exists() and output.parent.is_dir()
    assert not any(p.is_symlink() for p in [output, *output.parents])
    task = Task.get_task(task_id=submission['task_id']);task.reload()
    assert str(task.status) == 'completed'
    source = task.data.script.diff.encode()
    assert hashlib.sha256(source).hexdigest() == SUPPLEMENT_SHA
    assert task.get_parameters()['General/delta_publication_task'] == submission['delta_publication_task']
    names = ['resource-readonly', 'supplement-terminal.json']
    assets = {name: task.artifacts[name] for name in names}
    identity = {name: (a.url, a.size, a.hash) for name, a in assets.items()}
    output.mkdir()
    raw = {}
    for name in names:
        payload = read_artifact(assets[name], Session(), requests.get)
        with (output / (name + '.registered-bytes')).open('xb') as saved:
            saved.write(payload)
        assert hashlib.sha256((output / (name + '.registered-bytes')).read_bytes()).hexdigest() == assets[name].hash
        raw[name] = payload
    task.reload()
    assert str(task.status) == 'completed' and task.data.script.diff.encode() == source
    assert all((task.artifacts[n].url, task.artifacts[n].size, task.artifacts[n].hash) == identity[n] for n in names)
    result = validate(task_id=task.id, status=str(task.status), actual_task_source=source,
                      original_probe_source=Path(original_probe).read_bytes(),
                      original_collector_source=Path(original_collector).read_bytes(),
                      manifest_raw=Path(manifest).read_bytes(),
                      terminal_raw=raw['supplement-terminal.json'],
                      resource_raw=raw['resource-readonly'], now=datetime.datetime.now(datetime.timezone.utc))
    result.update(registered_and_saved_report_full_SHA_verified=True,
                  actual_task_metadata_refreshed_before_and_after_readback=True,
                  submission_or_enqueue_performed=False,
                  original_probe_records_modified=False)
    with (output / 'composite-resource-full-readback.json').open('x') as saved:
        json.dump(result, saved, indent=2, allow_nan=False);saved.write('\n')
    return result
