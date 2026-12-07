"""Prepared only: one authenticated read of the original registered code asset.

Run on 112 only after the specific retry approval. Never execute on Mac.
No source import, model/data read, publication, or automatic retry.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
from urllib.parse import urlsplit

TASK = '7a7586375f1c467b91956abf3a681d21'
SIZE = 1207564
SHA = 'f3649c4232ac29379b3a0eb39b4965bd61d284a7a0e365e40292001da8c1547f'
HOST = 'http://10.100.34.118:8081'
ROOT = Path('/home/lbin/rbf-C-original-training-source-provenance-20261107')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--specific-human-approval-record', type=Path, required=True)
    ap.add_argument('--approval-record-sha256', required=True)
    args = ap.parse_args()
    assert not __import__('sys').flags.optimize
    assert Path('/home/lbin').is_dir() and os.uname().sysname == 'Linux'
    approval_bytes = args.specific_human_approval_record.read_bytes()
    assert digest(approval_bytes) == args.approval_record_sha256
    approval = json.loads(approval_bytes)
    assert approval['specific_authenticated_original_code_read_retry_approved'] is True
    assert approval['task_id'] == TASK and approval['artifact'] == 'code'
    assert approval['expected_sha256'] == SHA and approval['attempts'] == 1
    assert approval['automatic_retry'] is False
    assert approval['actual_human_reply']
    out = args.output.absolute()
    assert out.is_relative_to(ROOT) and not out.exists()
    assert not any(p.is_symlink() for p in (out, *out.parents))
    os.environ['CLEARML_FILES_HOST'] = HOST
    from clearml import Task
    from clearml.backend_api.session import Session
    from clearml.backend_interface.base import InterfaceBase
    import requests
    assert Session.get_files_server_host().rstrip('/') == HOST
    pointer_bytes = (ROOT / 'SPD1337-frozen-training-source-pointers.json').read_bytes()
    assert digest(pointer_bytes) == 'acec9244df31c33622fd2cb0485868d758ebd91cee32a77589149084493b94d6'
    expected = json.loads(pointer_bytes)['named_original_training_source_sha256']
    assert len(expected) == 9
    assert all(not Path(name).is_absolute() and '..' not in Path(name).parts for name in expected)
    task = Task.get_task(task_id=TASK)
    artifact = task.artifacts['code']
    assert artifact.hash == SHA
    original = urlsplit(artifact.url)
    assert original.scheme == 'http'
    assert original.netloc in ('10.100.35.118:8081', '10.100.34.118:8081')
    assert not original.query and not original.fragment
    assert TASK in original.path and original.path.endswith('/artifacts/code/code.tar.gz')
    out.mkdir()
    write_json(out / 'attempt.json', {'task': TASK, 'approval_sha256': digest(approval_bytes), 'automatic_retry': False})
    try:
        headers = InterfaceBase._get_default_session().add_auth_headers({})
        with requests.get(HOST + original.path, headers=headers, stream=True,
                          allow_redirects=False, timeout=(10, 30)) as response:
            assert response.status_code == 200
            if response.headers.get('Content-Length') is not None:
                assert int(response.headers['Content-Length']) == SIZE
            count = 0
            hasher = hashlib.sha256()
            archive = out / 'original-code.tar.gz'
            with archive.open('xb') as stream:
                for block in response.iter_content(65536):
                    count += len(block)
                    assert count <= SIZE
                    stream.write(block)
                    hasher.update(block)
        assert count == SIZE and hasher.hexdigest() == SHA
        records = []
        with tarfile.open(archive, 'r:gz') as reader:
            members = reader.getmembers()
            for name, pin in expected.items():
                matches = [m for m in members if m.name == name or m.name.endswith('/' + name)]
                assert len(matches) == 1 and matches[0].isfile()
                assert matches[0].size < 1048576
                data = reader.extractfile(matches[0]).read()
                assert digest(data) == pin
                destination = out / 'matched-original-sources' / name
                assert destination.is_relative_to(out / 'matched-original-sources')
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('xb') as stream:
                    stream.write(data)
                records.append({'path': name, 'bytes': len(data), 'sha256': pin})
        write_json(out / 'complete-readback.json', {
            'task': TASK, 'archive_bytes': count, 'archive_sha256': SHA,
            'named_sources': records, 'all_nine_match': True,
            'source_executed': False, 'training_rows_or_weights_read': False,
            'full_C_accepted': False, 'automatic_retry': False})
    except BaseException as error:
        write_json(out / 'failure.json', {'error_type': type(error).__name__,
                   'error': str(error), 'automatic_retry': False,
                   'partial_outputs_preserved': True, 'full_C_accepted': False})
        raise


if __name__ == '__main__':
    main()
