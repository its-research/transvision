"""Preserve small 0094 evidence and verify the saved external bytes on Linux."""
from pathlib import Path
import argparse
import datetime
import hashlib
import io
import json
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
CURRENT = Path('/home/lbin/rbf0094-cache8-collection-20261110')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def ordinary(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), str(path)
    return path


def state(path):
    s = ordinary(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pack', 'verify'])
    parser.add_argument('--phase', choices=['collection', 'index24'], required=True)
    parser.add_argument('--external-path')
    args = parser.parse_args()
    archive = ROOT / ('0094-' + args.phase + '-small-evidence.tar')
    manifest = ROOT / ('0094-' + args.phase + '-archive-manifest.json')
    if args.mode == 'pack':
        terminal = json.loads((ROOT / '0094-collection-terminal.json').read_bytes())
        assert terminal['state']['ExitCode'] == 0 and terminal['state']['Status'] == 'exited'
        receipt = CURRENT / 'final-collection-on112-once/first0094-complete-source-target-factor-readback.json'
        r = json.loads(receipt.read_bytes())
        assert r['original_six_numeric_oracles_passed'] is True and r['factor_rows'] == 11314
        roots = [(CURRENT / 'final-collection-on112-once', 'collection'),
                 (CURRENT / 'source7-once', 'source7')]
        control_names = ['source-client-closure.json', 'collect_cache8_mapped.py',
                         '0094-collector-preparation.json', '0094-index24-preparation.json',
                         '0094-index24-mount-plan.json', 'join0094_cache8_index24.py',
                         'local_collection_transport_adapter_0094.py',
                         'run_0094_collection_on112.py', 'archive_0094_evidence_on112.py',
                         '0094-collection-launch-once.json', '0094-collection-actual-launch.json',
                         '0094-collection-docker-create.json', '0094-collection-terminal.json',
                         '0094-collection-stdout.log', '0094-collection-stderr.log']
        selected = {}
        for folder, prefix in roots:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    selected[prefix + '/' + path.relative_to(folder).as_posix()] = ordinary(path)
        for name in control_names:
            selected['control/' + name] = ordinary(ROOT / name)
        closure = json.loads((ROOT / 'source-client-closure.json').read_bytes())
        selected['client/source-client-terminal-observation.json'] = ordinary(closure['raw_observation_path'])
        if args.phase == 'index24':
            index = ROOT / 'index24-output/original1337-twentyfour-targets-twentyfour-factors-current-source-join-20261110.json'
            j = json.loads(index.read_bytes())
            assert j['full_scoped_qualified_sequences'] == 24 and j['full_scoped_qualified_events'] == 3425
            assert j['factor_qualified_rows'] == 89628 and j['full46_accepted'] is False
            for path in sorted((ROOT / 'index24-output').glob('*.json')):
                selected['index24/' + path.name] = ordinary(path)
            for name in ['0094-index24-launch-once.json', '0094-index24-terminal.json']:
                selected['control/' + name] = ordinary(ROOT / name)
            selected['preservation/collection-external-readback.json'] = ordinary(CURRENT / 'external-preservation-once/saved-external-full-SHA-proof.json')
        assert len(selected) == len(set(selected)) and len(selected) < 300
        before = {name: state(path) for name, path in selected.items()}
        assert all(meta[2] <= 2 * 1024**2 for meta in before.values())
        assert sum(meta[2] for meta in before.values()) < 64 * 1024**2
        pins = {}
        with archive.open('xb') as output:
            with tarfile.open(fileobj=output, mode='w', format=tarfile.USTAR_FORMAT) as tar:
                for name, path in selected.items():
                    assert not Path(name).is_absolute() and '..' not in Path(name).parts
                    raw = path.read_bytes()
                    assert len(raw) == before[name][2]
                    pins[name] = dict(bytes=len(raw), sha256=digest(raw))
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o444
                    tar.addfile(info, io.BytesIO(raw))
        assert {name: state(path) for name, path in selected.items()} == before
        raw = archive.read_bytes()
        result = dict(at=datetime.datetime.now().astimezone().isoformat(), phase=args.phase,
                      archive_path=str(archive), archive_bytes=len(raw), archive_SHA256=digest(raw),
                      members=pins, source_file_metadata_unchanged=True,
                      contains_only_small_evidence=True, Mac_SHA_or_numeric_computation=False)
        save(manifest, result)
        print(json.dumps(dict(archive=str(archive), bytes=len(raw), sha256=result['archive_SHA256'], members=len(pins))))
        return
    assert args.external_path and Path(args.external_path).is_absolute()
    expected = json.loads(ordinary(manifest).read_bytes())
    size = expected['archive_bytes']
    assert type(size) is int and 0 < size < 64 * 1024**2
    raw = sys.stdin.buffer.read(size + 1)
    assert len(raw) == size and sys.stdin.buffer.read(1) == b'', 'saved archive truncated or has trailing bytes'
    assert digest(raw) == expected['archive_SHA256']
    observed = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tar:
        for member in tar:
            path = Path(member.name)
            assert member.isfile() and not path.is_absolute() and '..' not in path.parts
            assert member.name not in observed
            data = tar.extractfile(member).read()
            assert len(data) == member.size
            observed[member.name] = dict(bytes=len(data), sha256=digest(data))
    assert observed == expected['members']
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), phase=args.phase,
                  external_path=args.external_path, archive_bytes=size, archive_SHA256=digest(raw),
                  expected_manifest_SHA256=digest(manifest.read_bytes()), members=len(observed),
                  external_saved_archive_and_all_members_full_SHA_passed_on112=True,
                  exact_EOF=True, Mac_SHA_or_numeric_computation=False,
                  full46_accepted=False, priority_training_admitted=False)
    destination = CURRENT / 'external-preservation-once' if args.phase == 'collection' else ROOT / 'index24-external-preservation-once'
    destination.mkdir(exist_ok=False)
    save(destination / 'saved-external-full-SHA-proof.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
