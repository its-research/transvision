"""Linux-only original0016 terminal-output inventory; never qualifies source seven.

Run only after the existing container exits. Read existing outputs without model,
oracle, database decoding, or changes to the job. The returned bytes still require
transport verification, original archive metadata refresh, and the separately
authorized seven-original-file SHA join before full acceptance.
"""
from pathlib import Path
import argparse
import base64
import hashlib
import importlib.util
import json
import platform
import subprocess

ROOT = Path('/home/lbin/rbf-original1337-first0016-cache-numeric-20261030')
CID = '961b003474345964da4538b66b2451ace9db4e32b5edbc3fa240c6637507bb83'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
CONTRACT = 'cbba179e118b72a804f1deda532e2b84f867b96369589fca90ee9acc8e19d72f'
MANIFEST = '0f1cce6095026aa628f326d69bda35b6af9f59bdcf136f4f05d06bab55d4f65f'
READER = '372e8b3fa3ae30822c13e5cbec752771b89f5482ccaa947fb88cefdc4efeb3b9'
SMALL_LIMIT = 2 * 1024**2


def stable_identity(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def pin(path):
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


def validate_completed_identity(inspect):
    state = inspect['State']
    assert inspect['Id'] == CID and inspect['Image'] == IMAGE
    assert '/job/run_first0016_complete_cache_candidate.py' in inspect['Args']
    assert state['Status'] == 'exited' and state['Running'] is False
    assert state['ExitCode'] == 0 and state['OOMKilled'] is False
    assert state['Dead'] is False and state['Restarting'] is False
    assert state['StartedAt'] == '2026-10-31T08:04:43.173268483Z'
    assert state['FinishedAt'] != '0001-01-01T00:00:00Z'


def collect(reader_path, postcheck_path, frozen_source_root):
    assert platform.system() == 'Linux', 'Remote Linux only; no Mac hashing'
    inspect = json.loads(subprocess.check_output(['docker', 'inspect', CID], text=True))[0]
    validate_completed_identity(inspect)  # No directory hashing while job is live.
    assert ROOT.is_dir() and not any(p.is_symlink() for p in (ROOT, *ROOT.parents))
    contract_path = member_path(ROOT, 'first0016-complete-cache-candidate-contract.json')
    manifest_path = member_path(ROOT, 'candidate-stage-manifest.json')
    assert pin(contract_path)['sha256'] == CONTRACT
    assert pin(manifest_path)['sha256'] == MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    for item in manifest['files']:
        assert pin(member_path(ROOT, item['name'])) == {k: item[k] for k in ('bytes', 'sha256')}
    sealed = json.loads(member_path(ROOT, 'sealed.json').read_bytes())
    files, large = {}, []
    for path in sorted(ROOT.rglob('*')):
        assert not path.is_symlink(), 'Symlink forbidden in original output tree'
        if not path.is_file():
            continue
        rel = str(path.relative_to(ROOT))
        spec = pin(member_path(ROOT, rel))
        if spec['bytes'] > SMALL_LIMIT:
            large.append(dict(name=rel, **spec))
        else:
            raw = path.read_bytes()
            assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
            files[rel] = dict(base64=base64.b64encode(raw).decode(), **spec)
    assert large == [dict(name='sample/sequence-0.compact.sqlite.gz',
                          bytes=sealed['stored_bytes'], sha256=sealed['stored_sha256'])]
    reader_path = reader_path.absolute()
    assert pin(reader_path)['sha256'] == READER
    spec = importlib.util.spec_from_file_location('pinned0016_terminal_reader', reader_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    numeric = module.read_completed_reports(ROOT, postcheck_path, frozen_source_root)
    logs = subprocess.run(['docker', 'logs', CID], capture_output=True, check=True)
    for name, raw in [('numeric.stdout.log', logs.stdout), ('numeric.stderr.log', logs.stderr)]:
        assert name not in files and len(raw) <= SMALL_LIMIT
        files[name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                           base64=base64.b64encode(raw).decode())
    final = json.loads(subprocess.check_output(['docker', 'inspect', CID], text=True))[0]
    validate_completed_identity(final)
    assert final['State'] == inspect['State'], 'Terminal container state changed'
    return dict(kind='original0016_remote_terminal_output_inventory_only',
                container_identity={k: inspect[k] for k in ('Id', 'Image', 'Path', 'Args', 'Name')},
                state=inspect['State'], files=files, large_files=large,
                contract_sha256=CONTRACT, stage_manifest_sha256=MANIFEST,
                all_manifest_members_current_SHA_passed=True,
                numeric_report_check=numeric,
                original7_current_SHA_still_required=True,
                archive_metadata_refresh_still_required=True,
                saved_transport_bytes_remote_SHA_still_required=True,
                full_scoped_acceptance=False, full46_accepted=False,
                priority_training_admitted=False, numeric_oracles_reexecuted=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--postcheck', type=Path, required=True)
    parser.add_argument('--frozen-source-root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.reader, args.postcheck, args.frozen_source_root)))
