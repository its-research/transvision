"""Prepare train measurement schedules, frozen configurations, and evaluator GT."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

from audit_native_baseline_inputs import REPO, ROOT, original_path
from collect_native_clearml import CoverageReader, OUT
from dispatch_native_pair_binding import asset
from prepare_native_resource_grid import GRID
from read_native_metric_receipt import digest

TRAIN = ROOT / 'native-resource-train-input-readback.json'
GRID_READBACK = ROOT / 'native-resource-grid-readback.json'
OUTPUT = ROOT / 'native-resource-train-input-package.json'


def registered_caches(cohorts):
    marker = OUT / 'native-pair-input-upload.json'
    archive_path = OUT / 'native-pair-train-inputs.tar.gz'
    task = CoverageReader().get_task(json.loads(marker.read_bytes())['task'])
    assert task['status'] == 'completed'
    source = asset(task, 'pair-train-inputs')
    assert source['bytes'] == archive_path.stat().st_size and source['sha256'] == digest(archive_path)
    prefixes = {f'cache-{seed}': row['cache_manifest']['sha256'] for seed, row in cohorts['0'].items()}
    wanted = {f'{name}/manifest.json': pin for name, pin in prefixes.items()}
    wanted['pair-inputs.json'] = None
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            assert member.isfile()
            pin = wanted.pop(member.name)
            with archive.extractfile(member) as stream:
                content = stream.read()
            if pin is None:
                specs = json.loads(content)
                assert {row['cache']: row['cache_sha256'] for row in specs.values()} == prefixes
            else:
                assert hashlib.sha256(content).hexdigest() == pin
                assert json.loads(content)['split'] == 'train'
            if not wanted:
                break
    assert not wanted, sorted(wanted)
    return dict(asset=source, cache_manifest_sha256=prefixes, extract_prefixes=sorted(prefixes))


def main():
    train = json.loads(TRAIN.read_bytes())
    grid = json.loads(GRID_READBACK.read_bytes())
    assert grid['train_input_readback_sha256'] == digest(TRAIN)
    assert train['official_train_only'] is True and train['protocol']['split'] == 'train'
    cohorts = train['groups_by_delay_us']
    assert set(cohorts) == {'0', '100000', '200000'}
    cache_source = registered_caches(cohorts)
    print('RESOURCE_TRAIN_CACHE_REUSE_VERIFIED', cache_source['asset']['bytes'], flush=True)

    files, file_pins, generated = {}, {}, {}

    def bind(name, record):
        source = original_path(record)
        assert file_pins.setdefault(name, record['sha256']) == record['sha256']
        files.setdefault(name, source)
        return dict(path=name, sha256=record['sha256'])

    seed_admissions = {}
    schedules = {}
    for delay, rows in cohorts.items():
        assert set(rows) == {'1337', '2027', '3407'}
        schedules[delay] = {}
        for seed, row in rows.items():
            assert row['cache_manifest']['sha256'] == cache_source['cache_manifest_sha256'][f'cache-{seed}']
            admission = {key: bind(f'nominal/{rec["sha256"]}', rec) for key, rec in row['resolved_nominal_admission'].items()}
            assert seed_admissions.setdefault(seed, admission) == admission
            schedule = bind(f'schedules/{seed}/{delay}.jsonl', row['schedule'])
            schedules[delay][seed] = dict(schedule=schedule, cache=f'cache-{seed}',
                cache_manifest_sha256=row['cache_manifest']['sha256'], checkpoint_sha256=row['checkpoint']['sha256'])
    for seed, admission in seed_admissions.items():
        generated[f'nominal-admission/{seed}.json'] = json.dumps(admission, sort_keys=True).encode()

    gt_record = cohorts['0']['1337']['gt_manifest']
    assert all(row['gt_manifest'] == gt_record for rows in cohorts.values() for row in rows.values())
    gt_path = original_path(gt_record)
    gt = json.loads(gt_path.read_bytes())
    assert gt['protocol'] == train['protocol'] and gt['frames'] == 7105
    assert gt['ground_truth']['sha256'] == train['gt_payload_sha256']
    label = Path(gt['ground_truth']['path'])
    assert not label.is_absolute() and '..' not in label.parts
    bind('evaluation/manifest.json', gt_record)
    bind(f'evaluation/{label}', dict(path=str(gt_path.parent / label), sha256=gt['ground_truth']['sha256']))

    frozen = json.loads((GRID/'manifest.json').read_bytes())['candidates']
    original = {original_path(row).stem: row for row in frozen}
    configurations = {}
    for row in grid['candidates']:
        name = row['name']
        record = original.get(name, dict(path=str(REPO/'configs/event_track_v2x/paper'/f'{name}.json'),
                                         sha256=row['configuration_sha256']))
        assert record['sha256'] == row['configuration_sha256']
        configurations[name] = bind(f'configurations/{name}.json', record)
    assert len(configurations) == 44 and len(schedules) == 3
    manifest = dict(kind='v2v_train_resource_input_index_v1', protocol=train['protocol'], candidates=configurations,
                    seed_inputs=schedules, nominal_admissions={seed: f'nominal-admission/{seed}.json' for seed in seed_admissions},
                    evaluator_gt_manifest='evaluation/manifest.json', registered_train_cache_source=cache_source)
    generated['resource-train-inputs.json'] = json.dumps(manifest, sort_keys=True).encode()

    pins = dict(train_readback_sha256=digest(TRAIN), grid_readback_sha256=digest(GRID_READBACK))
    package = OUT / f"native-resource-train-inputs-{pins['grid_readback_sha256'][:12]}.tar.gz"
    temporary = package.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=2) as archive:
        for name, path in sorted(files.items()):
            archive.add(path, arcname=name, recursive=False)
        for name, raw in sorted(generated.items()):
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))
    checks = dict(file_pins)
    checks.update({name: hashlib.sha256(raw).hexdigest() for name, raw in generated.items()})
    with tarfile.open(temporary, 'r:gz') as archive:
        assert len(archive.getnames()) == len(checks) and set(archive.getnames()) == checks.keys()
        for member in archive:
            assert member.isfile()
            with archive.extractfile(member) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == checks[member.name]
    temporary.replace(package)
    receipt = dict(kind='v2v_train_resource_input_package_v1', **pins, archive=str(package),
        archive_bytes=package.stat().st_size, archive_sha256=digest(package), members=checks, cohorts=9,
        candidate_count=44, reused_train_cache_source=cache_source, resource_trials_started=False)
    pending = OUTPUT.with_suffix('.partial')
    pending.write_text(json.dumps(receipt, indent=2) + '\n')
    pending.replace(OUTPUT)
    print(OUTPUT, flush=True)


if __name__ == '__main__':
    main()
