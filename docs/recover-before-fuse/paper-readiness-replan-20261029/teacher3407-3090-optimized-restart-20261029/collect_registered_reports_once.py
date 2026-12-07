"""Preserve registered per-sequence artifacts without admitting a full teacher.

One bounded read only. No numeric execution, queue changes, Task mutations,
automatic retries, report rewriting, final source join, or training admission.
The original completed-task collector remains mandatory and unchanged.
"""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
DISPATCH = HERE / 'dispatch'
RELEASE_SHA = '8f97111814bfb4f1306e7506af8f8407fe61bbac8592182e339778de1d47c482'
STATE_SHA = '641c4d0b45bac7119638d5efb705c2c6267a74d3451f1bc469065f078c242f63'
TASK = '18abed2123c14d63ac411ec7ea6ba611'
FILES_HOST = 'http://10.100.34.118:8081/'
PREFIXES = ('log-', 'process-', 'execution-', 'independent-targets-')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4194304), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path, digest):
    assert sha(path) == digest
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def validate_identity(task, release, state):
    assert task.id == TASK == state['task_id']
    assert state['release_sha256'] == RELEASE_SHA
    assert sha(release['bootstrap']['path']) == state['source_sha256'] == release['bootstrap']['sha256']
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == state['source_sha256']
    assert task.data.to_dict()['container']['image'] == release['frozen_image']
    assert state['overlay_sha256'] == release['optimized_overlay']['sha256']
    assert state['manifest_sha256'] == release['candidate_manifest']['sha256']
    params = task.get_parameters()
    assert params['General/input_sha256'] == 'b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
    assert params['General/optimized_overlay_sha256'] == state['overlay_sha256']
    # Status is deliberately not a success predicate: failed/stopped attempts
    # may also have useful registered bytes that must be preserved.


def selected_artifacts(artifacts, sequence_ids):
    result = {}
    for name, item in artifacts.items():
        for prefix in PREFIXES:
            if name.startswith(prefix) and name[len(prefix):] in sequence_ids:
                assert Path(name).name == name
                assert item.url.startswith(FILES_HOST)
                assert type(item.size) is int and item.size > 0
                assert isinstance(item.hash, str) and len(item.hash) == 64
                int(item.hash, 16)
                result[name] = item
    return result


def main():
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    release = read(DISPATCH / 'release.json', RELEASE_SHA)
    state = read(DISPATCH / 'replace-state.json', STATE_SHA)
    manifest = read(release['candidate_manifest']['path'], state['manifest_sha256'])
    ids = {x['sequence_id'] for x in manifest['rows'] if x['sequence_id'] != '0087'}
    assert len(ids) == 45 and release['sealed_for_execution'] is True
    task = Task.get_task(task_id=TASK)
    task.reload()
    validate_identity(task, release, state)
    artifacts = selected_artifacts(dict(task.artifacts), ids)
    root = DISPATCH / 'incremental-report-readback'
    assert not any(p.is_symlink() for p in (root, *root.parents))
    root.mkdir(exist_ok=True)
    assert shutil.disk_usage(root).free > sum(x.size for x in artifacts.values()) + 1024**3
    downloaded = {}
    session = Session()
    for name, artifact in sorted(artifacts.items()):
        folder = root / (name + '-' + artifact.hash)
        receipt_path = folder / 'complete-byte-readback.json'
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_bytes())
            dest = folder / 'original.artifact'
            assert receipt['task_id'] == TASK and receipt['name'] == name
            assert receipt['sha256'] == artifact.hash and receipt['bytes'] == artifact.size
            assert dest.stat().st_size == artifact.size and sha(dest) == artifact.hash
        else:
            # An existing incomplete folder is a failed/unknown prior read,
            # not permission to restart or overwrite that read.
            folder.mkdir(exist_ok=False)
            write(folder / 'read-start.json', dict(task_id=TASK, name=name,
                  bytes=artifact.size, sha256=artifact.hash, automatic_retry=False))
            dest = folder / 'original.artifact'
            with requests.get(artifact.url,
                    headers=session.add_auth_headers({'Accept-Encoding': 'identity'}),
                    stream=True, allow_redirects=False, timeout=(20, 120)) as response:
                assert response.status_code == 200
                response.raw.decode_content = False
                with dest.open('xb') as stream:
                    for block in iter(lambda: response.raw.read(4194304), b''):
                        stream.write(block)
            assert dest.stat().st_size == artifact.size and sha(dest) == artifact.hash
            receipt = dict(task_id=TASK, name=name, bytes=artifact.size, sha256=artifact.hash,
                           all_original_bytes_read_back=True, numerical_acceptance=False,
                           original_report_rewritten=False)
            write(receipt_path, receipt)
        downloaded[name] = dict(path=str(dest), bytes=artifact.size, sha256=artifact.hash)
    # Preserve bytes even if one member signals a failure; do not count it as
    # a successful report, and leave original final source checks untouched.
    sequences = {}
    for sid in sorted(ids):
        names = [prefix + sid for prefix in PREFIXES]
        present = [n for n in names if n in downloaded]
        if not present:
            continue
        item = dict(registered_and_SHA_preserved=present, quartet_complete=len(present) == 4,
                    numerical_acceptance=False, full_teacher_admitted=False)
        if len(present) == 4:
            process = read(downloaded['process-' + sid]['path'], downloaded['process-' + sid]['sha256'])
            execution = read(downloaded['execution-' + sid]['path'], downloaded['execution-' + sid]['sha256'])
            report = read(downloaded['independent-targets-' + sid]['path'], downloaded['independent-targets-' + sid]['sha256'])
            item['reported_sequence_matches'] = execution.get('sequence') == report.get('sequence_id') == sid
            item['child_reports_success'] = (process.get('exit_code') == 0
                and process.get('automatic_retry') is False and execution.get('failure') is None)
        sequences[sid] = item
    task.reload()
    validate_identity(task, release, state)
    for name, spec in downloaded.items():
        current = task.artifacts[name]
        assert current.hash == spec['sha256'] and current.size == spec['bytes']
        assert sha(spec['path']) == spec['sha256']
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    result = dict(kind='teacher3407_registered_partial_bytes_preservation_v1', at=now.isoformat(),
        task_id=TASK, task_status=str(task.status), release_sha256=RELEASE_SHA,
        submission_sha256=STATE_SHA, downloaded=downloaded, sequences=sequences,
        preserved_artifact_count=len(downloaded), final_completed_task_collection_still_required=True,
        full46_source_join_still_required=True, scientific_acceptance=False,
        teacher_or_Task_modified=False, model_or_numeric_executed=False, automatic_retry=False)
    path = root / ('snapshot-' + now.strftime('%Y%m%dT%H%M%S%f') + '.json')
    write(path, result)
    print(json.dumps(dict(path=str(path), task_status=str(task.status),
                          preserved_artifacts=len(downloaded), scientific_acceptance=False)))


if __name__ == '__main__':
    main()
