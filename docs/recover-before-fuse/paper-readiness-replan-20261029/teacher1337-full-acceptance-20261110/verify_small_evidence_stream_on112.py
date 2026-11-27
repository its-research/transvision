"""Verify an externally saved small archive against every retained Linux file."""
from pathlib import Path, PurePosixPath
import argparse
import datetime
import hashlib
import io
import json
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
SCOPES = {
    'diagnostic0022': (['0022-two-snapshot-diagnostic-once-20261110'], '0022-diagnostic-external-full-readback.json'),
    'failed0008-cache-route': (['0008-clearml-complete-readback-once',
        '0008-failed-collection-client-terminal.json', 'cache-v2-explicit-route-full-readback-once'],
        '0008-failed-cache-route-external-full-readback.json')}


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('scope', choices=SCOPES)
    args = parser.parse_args()
    roots, result_name = SCOPES[args.scope]
    expected = {}
    for name in roots:
        root = ROOT / name
        assert root.exists()
        paths = [root] if root.is_file() else list(root.rglob('*'))
        for path in paths:
            assert not any(p.is_symlink() for p in (path, *path.parents))
            if path.is_file():
                assert path.stat().st_size < 2 * 1024**2
                raw = path.read_bytes()
                expected[path.relative_to(ROOT).as_posix()] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    assert expected
    raw = sys.stdin.buffer.read(8 * 1024**2 + 1)
    assert 0 < len(raw) < 8 * 1024**2 and not sys.stdin.buffer.read(1)
    seen = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as archive:
        for member in archive:
            name = member.name
            path = PurePosixPath(name)
            assert not path.is_absolute() and '..' not in path.parts and path.parts[0] in roots
            if member.isdir():
                assert any(key.startswith(str(path) + '/') for key in expected)
                continue
            assert member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
            assert name in expected and name not in seen and member.size == expected[name]['bytes']
            data = archive.extractfile(member).read()
            seen[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            assert seen[name] == expected[name]
    assert seen == expected
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), scope=args.scope,
        archive_bytes=len(raw), archive_SHA256=hashlib.sha256(raw).hexdigest(), members=seen,
        all_original_small_files_SHA_and_exact_EOF_passed=True, Mac_SHA_or_numeric_computation=False)
    path = ROOT / result_name
    with path.open('x') as stream:
        json.dump(proof, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'scope': args.scope, 'members': len(seen), 'archive_bytes': len(raw),
        'archive_SHA256': proof['archive_SHA256'], 'proof_SHA256': hashlib.sha256(path.read_bytes()).hexdigest()}))


if __name__ == '__main__':
    main()
