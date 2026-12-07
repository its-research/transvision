"""Seal local scorer recipes only. No network, upload, task creation or enqueue."""
import copy
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTERNAL = Path('/Volumes/Data/test/recover-before-fuse')


def read(path):
    return json.loads(Path(path).read_text())


def spec(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return {'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned(path, expected):
    actual = spec(path)
    require(all(actual[k] == expected[k] for k in actual), 'bytes changed: ' + str(path))
    return actual


def evidence(path):
    return dict(path=str(path), **spec(path))


def build(seed):
    directory = HERE / f'full-scorer-seed{seed}-candidate-20261021/storage-optimized'
    reference_path = HERE / 'full-scorer-candidate-20261021/replacement-admission-20261021/prepared-submission.json'
    reference = read(reference_path)
    manifest_path = HERE / f'A100-complete-scorer-storage-payload-seed{seed}-20261021.json'
    manifest = read(manifest_path)
    plan_path = EXTERNAL / f'v2v{seed}-A100-complete-scorer-storage-payload-20261021/plan.json'
    plan = read(plan_path)
    plan_spec = spec(plan_path)
    require(plan_spec['sha256'] == manifest['plan_sha256'], 'plan manifest mismatch')
    require(plan['seed'] == seed and plan['world_size'] == 4 and plan['split'] == 'official_test', 'wrong scope')
    require(plan['complete_events'] == 5979 and len(plan['sequences']) == 9
            and sum(c['events'] for c in plan['cases']) == 5979, 'incomplete schedule')
    require(all(c['seed'] == seed for c in plan['cases']), 'mixed seeds')
    require(plan['branch_state_execution_authorized'] is False
            and plan['full_replay_authorized_by_this_plan'] is False, 'scope expanded')
    require(len(set(plan['expected_GPU_UUIDs'])) == 4, 'invalid UUID set')

    pins_path = directory / 'storage-entry-pins.json'
    pins = read(pins_path)
    for name, digest in pins.items():
        require(spec(directory / name)['sha256'] == digest, 'entry changed: ' + name)
    for name, row in plan['payload_members'].items():
        if row['kind'] == 'entry':
            pinned(row['path'], row)

    restoration_path = directory / 'local-restoration-import-control.json'
    restoration = read(restoration_path)
    weights_path = directory / 'full-weight-restoration-readback.json'
    weights = read(weights_path)
    for record in (restoration, weights):
        require(record['seed'] == seed and record['plan_sha256'] == plan_spec['sha256']
                and record['bootstrap_sha256'] == pins['bootstrap_complete_scorer.py'], 'stale restoration receipt')
    require(restoration['all_restored_bytes_verified'] is True
            and restoration['cache_files_restored'] == len(plan['cache_members'])
            and restoration['payload_files_restored_or_existing_verified'] == len(plan['payload_members']), 'restoration incomplete')
    require(weights['all_registered_archive_bytes_verified'] is True
            and weights['checkpoint_weights_restored'] is True
            and weights['source_task'] == plan['weights_archive']['task'], 'weights not restored')
    pinned(weights['archive']['path'], plan['weights_archive'])
    checkpoint_dir = Path(weights['archive']['path']).parent / 'checkpoint'
    for name, key in [('checkpoint.json', 'checkpoint_sha256'), ('weights.pt', 'weights_sha256')]:
        require(spec(checkpoint_dir / name)['sha256'] == plan[key] == weights[key], 'weight identity mismatch')

    transform_path = directory / 'storage-only-transform-evidence.json'
    for name, row in read(transform_path).items():
        require(row['inverse_storage_transform_AST_equal'] is True
                and row['optimized_sha256'] == pins[name]
                and spec(directory.parent / name)['sha256'] == row['original_sha256'], 'numeric source binding changed')
    controls_path = directory / 'terminal-case-join-controls-20261021.json'
    controls = read(controls_path)
    require(controls['checks_passed'] == 21 and controls['plan_sha256'] == plan_spec['sha256']
            and controls['collector_sha256'] == pins['collect_complete_scorer.py']
            and controls['controls_sha256'] == pins['check_terminal_case_join.py'], 'collector checks stale')

    uploads = {'qualification-plan': str(plan_path),
               'cache-archive': plan['cache_archive']['path'],
               'source-metadata': plan['source_metadata_archive']['path'],
               'runtime-dependencies': reference['upload_files']['runtime-dependencies']}
    assets = {'qualification-plan': plan_spec,
              'cache-archive': pinned(uploads['cache-archive'], plan['cache_archive']),
              'source-metadata': pinned(uploads['source-metadata'], plan['source_metadata_archive']),
              'runtime-dependencies': pinned(uploads['runtime-dependencies'], reference['recipe']['runtime_dependencies'])}
    recipe = copy.deepcopy(reference['recipe'])
    recipe.update(bootstrap_sha256=pins['bootstrap_complete_scorer.py'], qualification_plan=plan_spec)
    return dict(
        scope=f'seed{seed} official_test complete scorer; 5979 events; no tracker',
        seed=seed, recipe=recipe, upload_files=uploads, input_assets=assets,
        bootstrap_path=str(directory / 'bootstrap_complete_scorer.py'),
        expected_worker='10.100.34.18-A100:gpu4,5,6,7',
        expected_GPU_UUIDs=plan['expected_GPU_UUIDs'],
        storage_contract=plan['storage_contract'],
        checkpoint_qualification_sha256=plan['original_checkpoint_qualification_sha256'],
        model_binding={k: plan[k] for k in ('checkpoint_sha256', 'weights_sha256', 'weights_archive')},
        preparation_evidence=[evidence(p) for p in (manifest_path, pins_path, restoration_path,
                              weights_path, transform_path, controls_path, reference_path)],
        serial_resource_order=[2027, 1337, 3407],
        observed_resource_predecessor='7d4d3d5a5b3d4c24a8d45a10345a5a5d',
        resource_predecessor_is_scientific_qualification=False,
        pending_launch_conditions=[
            'Collect current scorer terminal outputs and investigate any new failure without automatic retry',
            'Resolve exact preceding task and check no existing attempt for this plan before creation',
            'Fresh four/eight worker physical intersection and GPU process checks; preserve teacher',
            'Fresh CPU RAM disk coexistence and GPU memory admission bound to this plan',
            'Verify Linux x86_64 Python3.12 torch2.6.0+cu124 and actual offline dependency imports',
            'Confirm applicable authority; preserve separate branch-state and tracker authorization gates',
            'Revalidate all sealed inputs and read back every uploaded artifact before enqueue'],
        prepared_only=True, task_created=False, resource_admitted=False, dispatch_ready=False,
        automatic_retry=False, scientific_acceptance=False,
        numeric_tolerance={'atol': 1e-4, 'rtol': 1e-4},
        teacher_modified=False, running_scorer_modified=False)


def main():
    # Validate both seeds before persisting either recipe. Existing files are
    # compared exactly, never silently overwritten after a source change.
    results = {seed: build(seed) for seed in (1337, 3407)}
    for seed, result in results.items():
        path = HERE / f'full-scorer-seed{seed}-candidate-20261021/storage-optimized/prepared-submission.json'
        if path.exists():
            require(read(path) == result, 'existing recipe differs: ' + str(path))
        else:
            with path.open('x') as stream:
                json.dump(result, stream, indent=2)
                stream.write('\n')
        print(json.dumps(dict(seed=seed, recipe=evidence(path), validated=True,
                             checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                             task_created=False, scientific_acceptance=False)))


if __name__ == '__main__':
    main()
