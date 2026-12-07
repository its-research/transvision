"""Create reviewed local overlay and SHA-pinned bootstrap; never publish or run."""
from pathlib import Path
import ast
import hashlib
import io
import json
import tarfile

P = Path(__file__).resolve().parent
ENTRY = P.parent / 'entry'
ROOT = P.parents[4]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pinned(path):
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def main():
    fixture = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028/test_large_synthetic_snapshot.py'
    assert fixture.is_file()
    target = ENTRY / 'synthetic_snapshot_fixture.py'
    raw = fixture.read_bytes()
    if target.exists():
        assert target.read_bytes() == raw
    else:
        target.write_bytes(raw)
    synthetic_pins = {name: sha(ENTRY / name) for name in ('teacher_jumps_scope.py', 'jumps_once.py', 'synthetic_snapshot_fixture.py')}
    text = (P / 'linux_synthetic_preflight.template.py').read_text().replace('__SYNTHETIC_PINS__', repr(synthetic_pins))
    ast.parse(text); (ENTRY / 'linux_synthetic_preflight.py').write_text(text)
    files = {path.name: pinned(path) for path in sorted(ENTRY.iterdir()) if path.is_file()}
    assert all(path.suffix in ('.py', '.json') for path in ENTRY.iterdir() if path.is_file())
    for path in ENTRY.glob('*.py'):
        compile(path.read_bytes(), str(path), 'exec')
    package = P / 'optimized-source-overlay.tar'
    assert not package.exists()
    with tarfile.open(package, 'w', format=tarfile.USTAR_FORMAT) as tar:
        for name, pin in files.items():
            raw = (ENTRY / name).read_bytes(); assert len(raw) == pin['bytes']
            member = tarfile.TarInfo(name); member.size = len(raw); member.mode = 0o644
            member.uid = member.gid = 0; member.mtime = 0
            tar.addfile(member, io.BytesIO(raw))
    with tarfile.open(package) as tar:
        seen = {}
        for member in tar:
            assert member.isfile() and member.name in files and member.name not in seen
            raw = tar.extractfile(member).read()
            seen[member.name] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        assert seen == files
    pins = dict(overlay_sha256=sha(package), overlay_bytes=package.stat().st_size,
                overlay_files=files, manifest_sha256=sha(ENTRY / 'candidate-input-manifest.json'))
    bootstrap = P / 'teacher3090_optimized_bootstrap.py'
    assert not bootstrap.exists()
    source = (P / 'teacher3090_optimized_bootstrap.template.py').read_text().replace('__PINNED_RELEASE__', repr(pins))
    compile(source, str(bootstrap), 'exec'); bootstrap.write_text(source)
    result = dict(kind='teacher3407_optimized_bootstrap_prepared_v1',
                  overlay=dict(path=str(package), **pinned(package)),
                  bootstrap=dict(path=str(bootstrap), **pinned(bootstrap)), pins=pins,
                  old_task_unchanged=True, source_published=False, numerical_execution=False,
                  automatic_retry=False, full_parallel_sequences=8, original_reserve_bytes=454501766510,
                  scientific_acceptance=False)
    with (P / 'bootstrap-materialization.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
