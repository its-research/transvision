"""Archive the small composite evidence; verify external bytes only on Linux."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import io
import json
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
COLLECTION = ROOT / '0010-composite-collection-container-output/collection-once'


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pack', 'verify'])
    parser.add_argument('--phase', choices=['collection', 'index25'], required=True)
    parser.add_argument('--external-path')
    args = parser.parse_args()
    original = ROOT / 'archive_0094_evidence_on112.py'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == '19277f9cad17a35038ba0eacafff0d5ac0da70a2aa4a6233ca1321ced76af8ed'
    spec = importlib.util.spec_from_file_location('original_small_archive_helpers', original)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    archive = ROOT / ('0010-' + args.phase + '-small-evidence.tar')
    manifest = ROOT / ('0010-' + args.phase + '-archive-manifest.json')
    if args.mode == 'pack':
        terminal = json.loads((ROOT / '0010-composite-collection-terminal.json').read_bytes())
        assert terminal['state']['Status'] == 'exited' and terminal['state']['ExitCode'] == 0
        assert terminal['state']['OOMKilled'] is False
        receipt = json.loads((COLLECTION / '0010-composite-source-target-factor-readback.json').read_bytes())
        assert receipt['original_numeric_exit_code'] == 1 and receipt['factor_repair_exit_code'] == 0
        assert receipt['original_six_numeric_oracles_passed'] is True and receipt['factor_rows'] == 2003
        roots = [(COLLECTION, 'collection'), (ROOT / 'source7-0010-once', 'source7')]
        controls = ['0010-source-client-terminal.json', '0010-original7-source-preparation.json',
                    'source7-plan-0010.json', 'source7-client-plan-0010.json',
                    'verify_original7_once.py', 'opaque_source_client.py', 'collect_0010_composite.py',
                    'audit_0010_composite.py', 'scoped_parse_source_reader.py', 'run_0010_collection_on112.py',
                    'archive_0010_evidence_on112.py', 'join0010_composite_index25.py',
                    '0010-composite-preparation-controls.json', '0010-source-transport-preparation.json',
                    '0010-composite-collection-launch-plan.json', '0010-composite-collection-launch-once.json',
                    '0010-composite-collection-docker-create.json', '0010-composite-collection-actual-launch.json',
                    '0010-composite-collection-terminal.json', '0010-composite-collection-stdout.log',
                    '0010-composite-collection-stderr.log', '0010-index25-preparation.json',
                    '0010-index25-mount-plan.json', 'run_0010_index_on112.py']
        selected = {}
        for folder, prefix in roots:
            for path in sorted(folder.rglob('*')):
                if path.is_file():
                    selected[prefix + '/' + path.relative_to(folder).as_posix()] = base.ordinary(path)
        for name in controls:
            selected['control/' + name] = base.ordinary(ROOT / name)
        selected['predecessor/index24-external-readback.json'] = base.ordinary(ROOT / 'index24-external-preservation-once/saved-external-full-SHA-proof.json')
        if args.phase == 'index25':
            index = ROOT / 'index25-output/original1337-twentyfive-targets-twentyfive-factors-current-source-join-20261110.json'
            value = json.loads(index.read_bytes())
            assert value['full_scoped_qualified_sequences'] == 25 and value['full_scoped_qualified_events'] == 3549
            assert value['factor_qualified_rows'] == 91631 and value['full46_accepted'] is False
            for path in sorted((ROOT / 'index25-output').glob('*.json')):
                selected['index25/' + path.name] = base.ordinary(path)
            for name in ['0010-index25-launch-once.json', '0010-index25-terminal.json']:
                selected['control/' + name] = base.ordinary(ROOT / name)
            selected['preservation/collection-external-readback.json'] = base.ordinary(ROOT / '0010-external-preservation-once/saved-external-full-SHA-proof.json')
        assert len(selected) < 300
        before = {name:base.state(path) for name, path in selected.items()}
        assert all(s[2] <= 2 * 1024**2 for s in before.values())
        assert sum(s[2] for s in before.values()) < 64 * 1024**2
        pins = {}
        with archive.open('xb') as output:
            with tarfile.open(fileobj=output, mode='w', format=tarfile.USTAR_FORMAT) as tar:
                for name, path in selected.items():
                    assert not Path(name).is_absolute() and '..' not in Path(name).parts
                    raw = path.read_bytes()
                    assert len(raw) == before[name][2]
                    pins[name] = dict(bytes=len(raw), sha256=base.digest(raw))
                    info = tarfile.TarInfo(name)
                    info.size = len(raw)
                    info.mode = 0o444
                    tar.addfile(info, io.BytesIO(raw))
        assert {name:base.state(path) for name, path in selected.items()} == before
        raw = archive.read_bytes()
        result = dict(at=datetime.datetime.now().astimezone().isoformat(), phase=args.phase,
                      archive_path=str(archive), archive_bytes=len(raw), archive_SHA256=base.digest(raw),
                      members=pins, source_file_metadata_unchanged=True, contains_only_small_evidence=True,
                      failed_scratch_preserved_in_place=True, Mac_SHA_or_numeric_computation=False)
        base.save(manifest, result)
        print(json.dumps(dict(archive=str(archive), bytes=len(raw), sha256=result['archive_SHA256'], members=len(pins))))
        return
    assert args.external_path and Path(args.external_path).is_absolute()
    expected = json.loads(base.ordinary(manifest).read_bytes())
    size = expected['archive_bytes']
    assert type(size) is int and 0 < size < 64 * 1024**2
    raw = sys.stdin.buffer.read(size + 1)
    assert len(raw) == size and sys.stdin.buffer.read(1) == b''
    assert base.digest(raw) == expected['archive_SHA256']
    observed = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tar:
        for item in tar:
            path = Path(item.name)
            assert item.isfile() and not path.is_absolute() and '..' not in path.parts and item.name not in observed
            data = tar.extractfile(item).read()
            assert len(data) == item.size
            observed[item.name] = dict(bytes=len(data), sha256=base.digest(data))
    assert observed == expected['members']
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), phase=args.phase,
                  external_path=args.external_path, archive_bytes=size, archive_SHA256=base.digest(raw),
                  expected_manifest_SHA256=base.digest(manifest.read_bytes()), members=len(observed),
                  external_saved_archive_and_all_members_full_SHA_passed_on112=True, exact_EOF=True,
                  Mac_SHA_or_numeric_computation=False, full46_accepted=False, priority_training_admitted=False)
    destination = ROOT / ('0010-external-preservation-once' if args.phase == 'collection' else 'index25-external-preservation-once')
    destination.mkdir(exist_ok=False)
    base.save(destination / 'saved-external-full-SHA-proof.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
