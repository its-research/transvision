"""Register one fully received original stage package and independently reread it."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from urllib.parse import urlsplit

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PREP = ROOT / 'future-stage-pack-preparation'
PAYLOAD = Path('/dev/shm/rbf1337-future-stage-packages-20261110')
SEQUENCES = ['0041', '0082', '0068', '0093', '0062', '0005', '0004']


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('sequence', choices=SEQUENCES)
    args = parser.parse_args()
    sid = args.sequence
    preparation = json.loads((PREP / 'preparation.json').read_bytes())
    pin = next(row for row in preparation['receivers'] if row['sequence'] == sid)
    assert pin['synthetic_controls_exit_code'] == 0 and pin['source_reversal_exact'] is True
    assert sha(PREP / ('pack_' + sid + '_once.py')) == pin['receiver_SHA256']
    manifest_path = PREP / ('manifest-' + sid + '.json')
    assert sha(manifest_path) == pin['manifest_SHA256']
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest['sequence'] == sid and manifest['seed'] == 1337
    root = PAYLOAD / ('sequence' + sid + '-once')
    complete = json.loads((root / 'complete.json').read_bytes())
    assert complete['status'] == 'completed' and complete['exact_input_EOF'] is True
    assert complete['scientific_execution'] is False and complete['Mac_computation'] is False
    assert complete['saved_members_full_SHA'] == len(manifest['files']) + 1
    assert complete['verified_original_files'] == [dict(name=row['name'], bytes=row['bytes'], SHA256=row['sha256'])
                                                  for row in manifest['files']]
    terminal_path = PREP / ('client-terminal-' + sid + '.json')
    terminal = json.loads(terminal_path.read_bytes())
    assert terminal['sequence'] == sid and terminal['automatic_retry'] is False
    assert type(terminal['actual_client_exit_code']) is int and terminal['actual_client_exit_code'] == 0
    assert terminal['source_metadata_stable'] is True and terminal['error'] is None
    assert terminal['source_before_metadata'] == terminal['source_after_metadata']
    assert terminal['Mac_SHA_or_numeric_computation'] is False
    assert len(terminal['source_before_metadata']) == len(manifest['files'])
    for observed, expected in zip(terminal['source_before_metadata'], manifest['files']):
        assert observed['name'] == expected['name'] and observed['bytes'] == expected['bytes']
        assert observed['logical_path'] == expected['source']
    archive = root / ('sequence' + sid + '-original-payload.tar')
    assert archive.stat().st_size == complete['archive_bytes'] and sha(archive) == complete['archive_SHA256']
    assert shutil.disk_usage(ROOT).free > 8 * 1024**3 + 32 * 1024**2
    reader_path = ROOT / 'verify_complete_artifact_archive.py'
    assert sha(reader_path) == '3828a6db592fc913b71eb05106c654ea71a84960b078266447579b79e1e99c5b'
    spec = importlib.util.spec_from_file_location('original_complete_archive_reader', reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    members = {row['name']: dict(bytes=row['bytes'], sha256=row['sha256']) for row in manifest['files']}
    members['candidate-stage-manifest.json'] = dict(bytes=manifest_path.stat().st_size, sha256=pin['manifest_SHA256'])
    output = PREP / ('publication-' + sid + '-once')
    output.mkdir(exist_ok=False)
    save(output / 'started.json', {'at': datetime.datetime.now().astimezone().isoformat(), 'sequence': sid,
        'user_instruction': '继续完成teacher1337的全部验收；推进1337完成',
        'scope': 'Original stage package preparation for authorized numerical acceptance',
        'automatic_retry': False, 'receiver_SHA256': pin['receiver_SHA256'],
        'client_terminal_SHA256': sha(terminal_path), 'pack_complete_SHA256': sha(root / 'complete.json'),
        'manifest_SHA256': pin['manifest_SHA256'], 'archive_bytes': complete['archive_bytes'],
        'archive_SHA256': complete['archive_SHA256'], 'original_sources_preserved': True})
    os.environ['CLEARML_API_HOST'] = 'http://10.100.35.118:8008'
    os.environ['CLEARML_FILES_HOST'] = 'http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = None
    try:
        task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
            task_name='teacher1337 original' + sid + ' stage package once 20261110',
            task_type=Task.TaskTypes.data_processing, detect_repository=False, packages=False)
        save(output / 'Task.json', {'task_id': task.id})
        task.output_uri = 'http://10.100.34.118:8081'
        task.mark_started()
        key = 'original' + sid + '-payload'
        assert task.upload_artifact(key, artifact_object=str(archive), delete_after_upload=False,
                                    wait_on_upload=True, retries=0)
        task.reload()
        artifact = task.artifacts[key]
        assert artifact.size == complete['archive_bytes'] and artifact.hash == complete['archive_SHA256']
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc == '10.100.34.118:8081'
        assert not url.username and not url.password
        with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                stream=True, allow_redirects=False, timeout=(15, 180)) as response:
            assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') == 'identity'
            response.raw.decode_content = False
            proof = reader.verify(response.raw, artifact.size, artifact.hash, members)
        save(output / 'full-registered-archive-and-members-readback.json', proof)
        assert archive.stat().st_size == artifact.size and sha(archive) == artifact.hash
        task.mark_completed()
        task.reload()
        assert str(task.status) == 'completed'
        assert task.artifacts[key].url == artifact.url and task.artifacts[key].hash == artifact.hash
        result = {'at': datetime.datetime.now().astimezone().isoformat(), 'sequence': sid, 'task_id': task.id,
            'artifact': key, 'bytes': artifact.size, 'sha256': artifact.hash, 'url': artifact.url,
            'manifest_SHA256': pin['manifest_SHA256'], 'registered_task_status': str(task.status),
            'full_archive_and_all_members_SHA_readback_passed': True,
            'actual_transport_client_exit_code': 0, 'source_metadata_stable': True,
            'original_stage_files_unmodified': True, 'automatic_retry': False,
            'numerical_execution': False, 'qualified_sequence': False, 'Mac_SHA_or_numeric_computation': False}
        save(output / 'complete.json', result)
        print(json.dumps(result))
    except BaseException as exc:
        save(output / 'failure.json', {'error_type': type(exc).__name__, 'error': str(exc),
            'task_id': task.id if task else None, 'automatic_retry': False, 'source_and_partial_artifacts_preserved': True})
        if task:
            task.mark_failed(status_reason='Stage publication failed; preserve; no automatic retry')
        raise


if __name__ == '__main__':
    main()
