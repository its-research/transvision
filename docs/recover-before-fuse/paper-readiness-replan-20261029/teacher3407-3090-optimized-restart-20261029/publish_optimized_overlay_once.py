"""Publish the frozen optimized package once, only with exact publication consent."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import tarfile

HERE = Path(__file__).resolve().parent
DEST = 'http://10.100.34.118:8081'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4194304), b''):
            h.update(block)
    return h.hexdigest()


def validate_archive(path, specification):
    assert path.stat().st_size == specification['bytes'] and sha(path) == specification['sha256']
    expected = specification['members']
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        assert len(members) == len(expected)
        assert len({m.name for m in members}) == len(members)
        assert {m.name for m in members} == set(expected)
        for member in members:
            assert member.isfile() and Path(member.name).name == member.name
            item = expected[member.name]
            assert member.size == item['bytes']
            assert hashlib.sha256(archive.extractfile(member).read()).hexdigest() == item['sha256']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--package-record', type=Path, required=True)
    parser.add_argument('--package-record-sha256', required=True)
    parser.add_argument('--authorization', type=Path, required=True)
    parser.add_argument('--authorization-sha256', required=True)
    args = parser.parse_args()
    assert sha(args.package_record) == args.package_record_sha256
    assert sha(args.authorization) == args.authorization_sha256
    spec = json.loads(args.package_record.read_bytes())
    auth = json.loads(args.authorization.read_bytes())
    assert auth['scope'] == 'teacher3407_3090_optimized_overlay_publication_once'
    assert auth['direct_human_reply_received'] is True and auth['approved'] is True
    assert auth['package_sha256'] == spec['sha256'] and auth['package_bytes'] == spec['bytes']
    assert auth['destination'] == DEST and auth['publication_count'] == 1
    package = Path(spec['path'])
    validate_archive(package, spec)
    # Set the approved destination before the SDK/session is imported.
    os.environ['CLEARML_FILES_HOST'] = DEST
    state_path = HERE / 'optimized-overlay-publication.json'
    assert not state_path.exists(), 'Inspect this exact attempt; no automatic upload/create retry'
    state = dict(at=datetime.datetime.now().astimezone().isoformat(), stage='create_requested',
                 sha256=spec['sha256'], bytes=spec['bytes'], destination=DEST,
                 authorization_sha256=args.authorization_sha256, package_record_sha256=args.package_record_sha256,
                 explicit_publication_authorized=True, task_id=None, automatic_retry=False)
    with state_path.open('x') as f:
        json.dump(state, f, indent=2)
    def record():
        temporary = state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + '\n')
        temporary.replace(state_path)
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    try:
        task = Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                           task_name='teacher3407 optimized3090 jumps-once source overlay 20261029',
                           task_type=Task.TaskTypes.data_processing)
        state.update(task_id=task.id, stage='created')
        record()
        task.output_uri = DEST
        state['stage'] = 'upload_requested'
        record()
        task.upload_artifact('optimized-source-overlay', artifact_object=str(package), wait_on_upload=True)
        task.reload()
        artifact = task.artifacts['optimized-source-overlay']
        assert artifact.hash == spec['sha256'] and artifact.size == spec['bytes']
        assert artifact.url.startswith(DEST + '/')
        state.update(stage='uploaded', url=artifact.url)
        record()
        readback = HERE / 'optimized-overlay-published-readback.tar'
        with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}),
                          stream=True, timeout=(20, 120), allow_redirects=False) as response:
            assert response.status_code == 200
            response.raw.decode_content = False
            with readback.open('xb') as f:
                for block in iter(lambda: response.raw.read(4194304), b''):
                    f.write(block)
        validate_archive(readback, spec)
        task.reload()
        assert task.artifacts['optimized-source-overlay'].hash == spec['sha256']
        assert task.artifacts['optimized-source-overlay'].size == spec['bytes']
        state.update(stage='full_SHA_readback_passed', all_members_SHA_equal=True,
                     member_count=len(spec['members']), readback_path=str(readback),
                     completed_at=datetime.datetime.now().astimezone().isoformat())
        record()
    except BaseException as exc:
        state.update(failure_type=type(exc).__name__, failure_at=datetime.datetime.now().astimezone().isoformat(),
                     incomplete_or_failed=True, preserved=True)
        record()
        raise
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
