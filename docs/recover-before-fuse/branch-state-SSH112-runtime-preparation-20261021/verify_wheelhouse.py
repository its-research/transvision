"""Byte-verify the pinned wheelhouse before isolated offline installation."""
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import unquote, urlsplit
import zipfile

ROOT = Path('/home/lbin/rbf-branch-state-runtime-20261021')
LOCK_SHA = '55003f23aa79243bd0f33145180f0899c30c2767861f1701bf5ce03286823f51'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def main():
    lock = ROOT / 'requirements.lock'
    assert digest(lock) == LOCK_SHA
    expected = {}
    for line in lock.read_text().splitlines():
        m = re.fullmatch(r'([A-Za-z0-9_.-]+) @ (https://\S+) --hash=sha256:([0-9a-f]{64})', line)
        assert m, 'unexpected locked requirement'
        name, url, pin = m.groups()
        parsed = urlsplit(url)
        assert parsed.hostname in {'files.pythonhosted.org', 'download.pytorch.org', 'download-r2.pytorch.org'}
        assert not parsed.username and not parsed.password and not parsed.query and not parsed.fragment
        filename = unquote(parsed.path.rsplit('/', 1)[-1])
        assert Path(filename).name == filename and filename.endswith('.whl') and filename not in expected
        expected[filename] = (name, pin)
    assert len(expected) == 26
    actual = list((ROOT / 'wheels').iterdir())
    assert {p.name for p in actual} == set(expected)
    rows = []
    offline_lines = []
    for filename, (name, pin) in expected.items():
        path = ROOT / 'wheels' / filename
        assert path.is_file() and not path.is_symlink() and digest(path) == pin
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            assert len({m.filename for m in members}) == len(members)
            for member in members:
                rel = PurePosixPath(member.filename)
                assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in member.filename
                assert (member.external_attr >> 16) & 0o170000 != 0o120000
            unpacked = sum(m.file_size for m in members)
        rows.append(dict(name=name, filename=filename, bytes=path.stat().st_size, sha256=pin, unpacked_bytes=unpacked))
        offline_lines.append(f'{name} @ {path.as_uri()} --hash=sha256:{pin}')
    unpacked = sum(row['unpacked_bytes'] for row in rows)
    required = 3 * unpacked + 2 * 1024**3
    free = shutil.disk_usage(ROOT).free
    assert free > required, 'insufficient conservative install staging headroom'
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), lock_sha256=LOCK_SHA,
                  packages=rows, wheel_bytes=sum(r['bytes'] for r in rows), unpacked_bytes=unpacked,
                  installation_headroom_bytes=required, disk_free_bytes=free,
                  environment_installed=False, workload_storage_admitted=False, GPU_experiment_started=False)
    with (ROOT / 'offline-requirements.lock').open('x') as stream:
        stream.write('\n'.join(offline_lines) + '\n')
    with (ROOT / 'wheelhouse-byte-readback.json').open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps(report))

if __name__ == '__main__':
    main()
