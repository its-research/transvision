"""One bounded diagnosis of the preserved 0022 crash under current continuation authority."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OLD = Path('/home/lbin/rbf-original1337-first0022-cache-numeric-20261031')
NAMESPACE = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')
CANONICAL = '/Volumes/Data/test/recover-before-fuse'
CID = 'aa1d1762c31fb1b10873a87510e2cbee54fe379cd839988094a125e06b86c171'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
DB = OLD / 'output/verification/rbf-one-database-fmkwcq4h/state.sqlite'
DB_SHA = 'b79bc99d6b88d64c94b00f1c0b5b8dc9f5a9dfaf2f43477784b5b188a995b4ed'
KEYS = ['a5efcf149603a8269e901bf0b45acace57e233494e12b185c7348485c29832d6',
        'a3bc4e8aefe6f8e8e4e3066068647162b7175b5c4a4a8643a34fd0fd9af904f2']
OUT = ROOT / '0022-two-snapshot-diagnostic-once-20261110'
NAME = 'rbf1337-0022-two-snapshot-diagnostic-once-20261110'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def stat(path):
    value = path.stat()
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns]


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    old = json.loads(subprocess.check_output(['docker', 'inspect', CID]))[0]
    assert old['Id'] == CID and old['Image'] == IMAGE
    assert old['State']['Status'] == 'exited' and old['State']['ExitCode'] == 139
    assert not old['State']['Running'] and not old['State']['OOMKilled']
    assert not OUT.exists(), 'Preserve every prior diagnostic; no automatic retry'
    assert shutil.disk_usage(ROOT).free > 8 * 1024**3 + 32 * 1024**2
    mem = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    assert int(mem['MemAvailable'].split()[0]) * 1024 > 8 * 1024**3
    entry = ROOT / 'event44-component43-minimal-candidate.py'
    oracle = NAMESPACE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/oracle.py'
    reader = OLD / 'runtime/compact_teacher_reader.py'
    pins = {DB: DB_SHA, oracle: '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5',
            reader: '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'}
    before = {str(path): stat(path) for path in pins}
    assert DB.stat().st_size == 1042268160
    for path, expected in pins.items():
        assert not any(p.is_symlink() for p in (path, *path.parents))
        assert sha(path) == expected
    compile(entry.read_bytes(), str(entry), 'exec')
    OUT.mkdir()
    output = OUT / 'output'
    output.mkdir()
    grant = {'scope': 'teacher1337-0022-event44-component43-two-snapshots-once',
        'explicit_user_approval_reference': 'Current chat: 继续完成teacher1337的全部验收…再推进剩余22个序列; latest continuation: 推进1337完成',
        'authorization_interpretation': 'Necessary bounded diagnosis within the user-authorized full acceptance continuation; user did not separately name these two witnesses.',
        'attempts': 1, 'automatic_retry': False, 'entry_sha256': sha(entry), 'witness_sha256': KEYS,
        'database_sha256': DB_SHA, 'oracle_sha256': pins[oracle], 'semantic_ATOL_RTOL': [1e-8, 1e-8],
        'attempt_output': '/diagnostic-output/attempt-once', 'whole_sequence_numeric_retry': False}
    save(OUT / 'authority.json', grant)
    save(OUT / 'source-before.json', {'pins': {str(k): v for k, v in pins.items()}, 'stat': before,
        'original_failed_container': {'id': CID, 'state': old['State']}, 'entry_SHA256': sha(entry)})
    command = ['docker', 'run', '--name', NAME, '--restart=no', '--pull=never', '--read-only', '--network=none',
        '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'PYTHONFAULTHANDLER=1',
        '--mount', 'type=bind,source=' + str(NAMESPACE) + ',target=' + CANONICAL + ',readonly',
        '--mount', 'type=bind,source=' + str(OLD / 'runtime') + ',target=/runtime,readonly',
        '--mount', 'type=bind,source=' + str(DB.parent) + ',target=/failure-database,readonly',
        '--mount', 'type=bind,source=' + str(entry) + ',target=/diagnostic.py,readonly',
        '--mount', 'type=bind,source=' + str(OUT / 'authority.json') + ',target=/authority.json,readonly',
        '--mount', 'type=bind,source=' + str(output) + ',target=/diagnostic-output',
        '--entrypoint', 'python3', IMAGE, '-B', '/diagnostic.py', '--execute-authorized-once',
        '--authority', '/authority.json', '--authority-sha256', sha(OUT / 'authority.json'),
        '--output', '/diagnostic-output/attempt-once']
    save(OUT / 'launch-request.json', {'at': datetime.datetime.now().astimezone().isoformat(),
        'command': command, 'automatic_retry': False, 'new_CPU_RAM_affinity_limits': False})
    with (OUT / 'stdout.log').open('xb') as stdout, (OUT / 'stderr.log').open('xb') as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr)
    actual = json.loads(subprocess.check_output(['docker', 'inspect', NAME]))[0]
    terminal = {'at': datetime.datetime.now().astimezone().isoformat(), 'container_id': actual['Id'],
        'state': actual['State'], 'actual_client_exit_code': result.returncode, 'whole0022_qualified': False,
        'automatic_retry': False, 'stdout_SHA256': sha(OUT / 'stdout.log'), 'stderr_SHA256': sha(OUT / 'stderr.log')}
    save(OUT / 'terminal.json', terminal)
    after = {str(path): stat(path) for path in pins}
    assert before == after
    for path, expected in pins.items():
        assert sha(path) == expected
    assert json.loads(subprocess.check_output(['docker', 'inspect', CID]))[0]['State'] == old['State']
    save(OUT / 'source-after.json', {'stat': after, 'all_pinned_SHA_unchanged': True, 'original_failure_preserved': True})
    print(json.dumps(terminal))


if __name__ == '__main__':
    main()
