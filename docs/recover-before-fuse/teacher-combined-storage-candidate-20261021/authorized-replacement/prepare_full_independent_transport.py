"""Stage pinned verifier sources and references; no numerical work or dispatch."""
import datetime
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'full-independent-runtime'
DEST = Path('/Volumes/Data/test/recover-before-fuse/teacher3407-authorized-replacement-20261021/full-independent-inputs')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    readiness_path = HERE / 'full-independent-entry-readiness.json'
    readiness_sha = sha(readiness_path)
    readiness = json.loads(readiness_path.read_text())
    assert readiness['task_id'] == '75f081a82a3a4d4eb115437c2e27e69c'
    sources = {}
    for name, row in readiness['files'].items():
        path = RUNTIME / name
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
        sources['runtime/' + name] = (path, row)
    assert not DEST.exists(), 'Preserve previous staging; inspect instead of overwriting'
    DEST.mkdir()
    # Import the already pinned byte-transport helper, not a numerical oracle.
    sys.path.insert(0, str(RUNTIME))
    from prepare_target_reference_bundle import prepare
    inventory = RUNTIME / 'target-reference-transport-inventory-20261021.json'
    refs = prepare(inventory, DEST / 'references')
    from relocated_references import RelocatedReferences
    RelocatedReferences(DEST / 'references', inventory, sha(inventory)).verify()
    files = dict(sources)
    for row in refs['files']:
        files['references/' + row['member']] = (DEST / 'references' / row['member'],
                                                dict(bytes=row['bytes'], sha256=row['sha256']))
    manifest = DEST / 'references/manifest.json'
    files['references/manifest.json'] = (manifest, dict(bytes=manifest.stat().st_size, sha256=sha(manifest)))
    archive = DEST / 'runtime-and-references.tar.gz'
    with archive.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode='w|') as tar:
                for name, (path, pin) in sorted(files.items()):
                    assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
                    info = tarfile.TarInfo(name)
                    info.size = pin['bytes']; info.mode = 0o644
                    with path.open('rb') as stream:
                        tar.addfile(info, stream)
    observed = {}
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            assert member.isfile() and member.name in files and member.name not in observed
            h = hashlib.sha256(); n = 0
            with tar.extractfile(member) as stream:
                for block in iter(lambda: stream.read(1024**2), b''):
                    n += len(block); h.update(block)
            observed[member.name] = dict(bytes=n, sha256=h.hexdigest())
            assert observed[member.name] == files[member.name][1]
    assert set(observed) == set(files)
    for path, pin in files.values():
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
    assert sha(readiness_path) == readiness_sha
    report = dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  producer_task_id=readiness['task_id'], readiness_sha256=readiness_sha,
                  archive=dict(path=str(archive), bytes=archive.stat().st_size, sha256=sha(archive)),
                  members=observed, source_files=len(sources), reference_files=10,
                  reference_bytes=refs['reference_bytes'], all_member_bytes_read_back=True,
                  target_atol=1e-8, target_rtol=1e-8, factor_atol=1e-4, factor_rtol=1e-4,
                  numerical_execution_performed=False, remote_uploaded=False, task_submitted=False,
                  remote_resource_admitted=False, scientific_acceptance=False,
                  remaining_inputs=['Successful complete producer collection and paired gate readback',
                                    'Full collection indexes and all46 registered sequence archives',
                                    'Fresh Linux CPU RAM disk environment admission including retained outputs'])
    (HERE / 'full-independent-transport-readback.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'members'}))


if __name__ == '__main__':
    main()
