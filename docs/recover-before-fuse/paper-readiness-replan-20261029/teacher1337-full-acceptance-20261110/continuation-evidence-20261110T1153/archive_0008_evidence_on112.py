"""Preserve the complete small-evidence set after full ClearML readback."""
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
COLLECTION = ROOT / '0008-clearml-complete-readback-once'
INDEX_NAME = 'original1337-twentysix-targets-twentysix-factors-current-source-join-20261110.json'


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['pack', 'verify'])
    parser.add_argument('--phase', choices=['collection', 'index26'], required=True)
    parser.add_argument('--external-path')
    args = parser.parse_args()
    original = ROOT / 'archive_0094_evidence_on112.py'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == '19277f9cad17a35038ba0eacafff0d5ac0da70a2aa4a6233ca1321ced76af8ed'
    spec = importlib.util.spec_from_file_location('frozen_small_archive_helpers', original)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    archive = ROOT / ('0008-' + args.phase + '-small-evidence.tar')
    manifest = ROOT / ('0008-' + args.phase + '-archive-manifest.json')
    if args.mode == 'pack':
        client = json.loads((ROOT / '0008-collection-client-terminal.json').read_bytes())
        receipt_path = COLLECTION / '0008-ClearML-complete-source-target-factor-readback.json'
        receipt = json.loads(receipt_path.read_bytes())
        assert type(client['actual_collection_client_exit_code']) is int and client['actual_collection_client_exit_code'] == 0
        assert client['collected_receipt_SHA256'] == base.digest(receipt_path.read_bytes())
        assert client['ClearML_task_id'] == receipt['ClearML_task_id']
        assert receipt['ClearML_task_status'] == 'completed'
        assert receipt['original_six_numeric_oracles_passed'] is True and receipt['factor_rows'] == 10579
        selected = {'collection/' + path.relative_to(COLLECTION).as_posix():base.ordinary(path)
                    for path in sorted(COLLECTION.rglob('*')) if path.is_file()}
        controls = ['0008-collection-client-terminal.json', '0008-collection-preparation.json',
                    '0008-four-gpu-attempt-once.json', '0008-four-gpu-preparation-v3.json',
                    '0008-four-gpu-synthetic-controls-v3.json', 'sequence0008_four_gpu_entry_v3.py',
                    'run_0008_four_gpu_v3.py', 'collect_0008_clearml.py',
                    'clearml_collection_transport_adapter.py', 'verify_complete_artifact_archive.py',
                    'verify_registered_source_seven.py', 'verify_0008_numerical_reports.py',
                    'original-source-and-capacity-inputs.json', 'complete-artifact-archive-controls-on112.json',
                    'archive_0008_evidence_on112.py', 'join0008_clearml_index26.py',
                    '0008-index26-preparation.json', '0008-index26-mount-plan.json', 'run_0008_index_on112.py']
        for name in controls:
            selected['control/' + name] = base.ordinary(ROOT / name)
        selected['predecessor/index24-external-readback.json'] = base.ordinary(ROOT / 'index24-external-preservation-once/saved-external-full-SHA-proof.json')
        if args.phase == 'index26':
            index = ROOT / 'index26-output' / INDEX_NAME
            value = json.loads(index.read_bytes())
            assert value['full_scoped_qualified_sequences'] == 26 and value['full_scoped_qualified_events'] == 3745
            assert value['factor_qualified_rows'] == 102210 and value['full46_accepted'] is False
            for path in sorted((ROOT / 'index26-output').glob('*.json')):
                selected['index26/' + path.name] = base.ordinary(path)
            for name in ['0008-index26-launch-once.json', '0008-index26-terminal.json']:
                selected['control/' + name] = base.ordinary(ROOT / name)
            selected['predecessor/index25-external-readback.json'] = base.ordinary(ROOT / 'index25-external-preservation-once/saved-external-full-SHA-proof.json')
            selected['preservation/collection-external-readback.json'] = base.ordinary(ROOT / '0008-external-preservation-once/saved-external-full-SHA-proof.json')
        assert 0 < len(selected) < 300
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
                      complete_large_registered_artifacts_independently_checked_before_collection=True,
                      all_original_sources_and_Cloud_outputs_preserved=True, Mac_SHA_or_numeric_computation=False)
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
    destination = ROOT / ('0008-external-preservation-once' if args.phase == 'collection' else 'index26-external-preservation-once')
    destination.mkdir(exist_ok=False)
    base.save(destination / 'saved-external-full-SHA-proof.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
