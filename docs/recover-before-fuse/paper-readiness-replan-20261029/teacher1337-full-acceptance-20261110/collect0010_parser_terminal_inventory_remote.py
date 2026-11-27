"""Read completed0010 on Linux; no oracle rerun or source7/full-scope acceptance."""
from pathlib import Path
import argparse
import base64
import datetime
import hashlib
import importlib.util
import json
import platform
import subprocess

ROOT = Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
CONTRACT = 'a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
MANIFEST = '49f39b5609ffea3cf248987f5b4e39bb30b598789395c763a27a7f7b7a5893a1'
READER = '0404b59ea6602724d4ebbc7c09b18fe4c1ea9c79c3645a268d23adc9e6ef0a51'
SMALL_LIMIT = 2 * 1024**2


def stable_identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def pin(path):
    assert platform.system() == 'Linux', 'No Mac hashing'
    before = stable_identity(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    assert stable_identity(path) == before, 'File changed during collection'
    return dict(bytes=before[2], sha256=h.hexdigest())


def member_path(root, name):
    rel = Path(name)
    assert not rel.is_absolute() and rel.parts and '..' not in rel.parts
    path = root / rel
    assert not any(p.is_symlink() for p in (path, *path.parents))
    assert path.is_file()
    return path


def validate_completed_identity(inspect, expected_cid, expected_started):
    assert len(expected_cid) == 64 and all(c in '0123456789abcdef' for c in expected_cid)
    assert expected_started.endswith('Z') and expected_started != '0001-01-01T00:00:00Z'
    datetime.datetime.fromisoformat(expected_started[:-1] + '+00:00')
    assert inspect['Id'] == expected_cid and inspect['Image'] == IMAGE
    assert inspect['Name'] == '/' + ROOT.name + '-numeric'
    assert '/job/run_sequence0010_payload_cache_retry.py' in inspect['Args']
    state = inspect['State']
    assert state['Status'] == 'exited' and state['Running'] is False
    assert state['ExitCode'] == 0 and state['OOMKilled'] is False
    assert state['Dead'] is False and state['Restarting'] is False
    assert state['StartedAt'] == expected_started
    assert state['FinishedAt'] != '0001-01-01T00:00:00Z'


def collect(reader_path, postcheck_path, frozen_source_root, expected_cid, expected_started):
    assert platform.system() == 'Linux', 'Remote Linux only'
    inspect = json.loads(subprocess.check_output(['docker', 'inspect', expected_cid], text=True))[0]
    validate_completed_identity(inspect, expected_cid, expected_started)
    assert ROOT.is_dir() and not any(p.is_symlink() for p in (ROOT, *ROOT.parents))
    assert pin(member_path(ROOT, 'sequence0010-payload-cache-retry-contract.json'))['sha256'] == CONTRACT
    manifest_path = member_path(ROOT, 'source-stage-manifest.json')
    assert pin(manifest_path)['sha256'] == MANIFEST
    for item in json.loads(manifest_path.read_bytes())['files']:
        assert pin(member_path(ROOT, item['name'])) == {k: item[k] for k in ('bytes', 'sha256')}
    sealed = json.loads(member_path(ROOT, 'real-sealed-storage.json').read_bytes())
    files, large = {}, []
    for path in sorted(ROOT.rglob('*')):
        assert not path.is_symlink(), 'Symlink forbidden in output tree'
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        value = pin(member_path(ROOT, rel))
        if value['bytes'] > SMALL_LIMIT:
            large.append(dict(name=rel, **value))
        else:
            raw = path.read_bytes()
            assert len(raw) == value['bytes'] and hashlib.sha256(raw).hexdigest() == value['sha256']
            files[rel] = dict(base64=base64.b64encode(raw).decode(), **value)
    assert large == [], 'The original0010 source gzip is external; no decoded scratch may remain'
    source = Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0010/sequence-0.compact.sqlite.gz')
    assert not any(p.is_symlink() for p in (source, *source.parents)) and source.is_file()
    source_gzip = pin(source)
    assert source_gzip == dict(bytes=sealed['stored_bytes'], sha256=sealed['stored_sha256'])
    reader_path = reader_path.absolute()
    assert pin(reader_path)['sha256'] == READER
    spec = importlib.util.spec_from_file_location('pinned0010_terminal_reader', reader_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    numeric = module.read_completed_reports(ROOT, postcheck_path, frozen_source_root)
    logs = subprocess.run(['docker', 'logs', expected_cid], capture_output=True, check=True)
    for name, raw in [('numeric.stdout.log', logs.stdout), ('numeric.stderr.log', logs.stderr)]:
        assert name not in files and len(raw) <= SMALL_LIMIT
        files[name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                           base64=base64.b64encode(raw).decode())
    final = json.loads(subprocess.check_output(['docker', 'inspect', expected_cid], text=True))[0]
    validate_completed_identity(final, expected_cid, expected_started)
    assert final['State'] == inspect['State'], 'Terminal state changed'
    return dict(kind='original0010_remote_terminal_inventory_only',
                container_identity={k: inspect[k] for k in ('Id', 'Image', 'Path', 'Args', 'Name')},
                state=inspect['State'], files=files, large_files=large,
                existing_source_gzip=source_gzip,
                contract_sha256=CONTRACT, stage_manifest_sha256=MANIFEST,
                all_manifest_members_current_SHA_passed=True, numeric_report_check=numeric,
                caller_must_bind_CID_and_start_to_original_attempt_receipt=True,
                original7_current_SHA_still_required=True, archive_metadata_refresh_still_required=True,
                saved_transport_bytes_remote_SHA_still_required=True,
                full_scoped_acceptance=False, full46_accepted=False,
                priority_training_admitted=False, numeric_oracles_reexecuted=False)


if __name__ == '__main__':
    assert platform.system() == 'Linux', 'Remote Linux only'
    parser = argparse.ArgumentParser()
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--postcheck', type=Path, required=True)
    parser.add_argument('--frozen-source-root', type=Path, required=True)
    parser.add_argument('--expected-cid', required=True)
    parser.add_argument('--expected-started-UTC', required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.reader, args.postcheck, args.frozen_source_root,
                             args.expected_cid, args.expected_started_UTC)))
