"""Compile a V2V train measurement plan from the staged, verified inputs."""
import argparse
import json
from pathlib import Path

from tools.event_track_v2x.scan_paper_resources import checked, fresh_directory, plan_scan, write
from transvision.models.event_track_v2x.paper_protocol import SEEDS
from read_native_metric_receipt import digest


def local_binding(path):
    return dict(path=str(path.resolve(strict=True)), sha256=digest(path))


def relocate(root, record):
    path = (root / record['path']).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError('resource input escapes its package')
    binding = dict(path=str(path), sha256=record['sha256'])
    checked(binding)
    return binding


def compile_measurement(*, inputs, input_package, cache_root, model_root, delay,
                        environment_lock, ci_reference, output, gpu_runtime=None):
    inputs = inputs.resolve(strict=True)
    cache_root = cache_root.resolve(strict=True)
    model_root = model_root.resolve(strict=True)
    receipt = json.loads(checked(input_package).read_bytes())
    if receipt['kind'] != 'v2v_train_resource_input_package_v1':
        raise ValueError('verified train input package receipt required')
    pins = receipt['members']

    def package_member(name):
        return relocate(inputs, dict(path=name, sha256=pins[name]))

    index = json.loads(Path(package_member('resource-train-inputs.json')['path']).read_bytes())
    if index['kind'] != 'v2v_train_resource_input_index_v1' or index['protocol']['split'] != 'train':
        raise ValueError('staged V2V train inputs required')
    if index['protocol']['dataset'] != 'v2v4real' or index['protocol']['evaluation_class'] != 'vehicle':
        raise ValueError('native V2V vehicle protocol required')
    checked(environment_lock)
    checked(ci_reference)
    if gpu_runtime is not None:
        checked(gpu_runtime)
    rows = index['seed_inputs'][str(delay)]
    cache_pins = index['registered_train_cache_source']['cache_manifest_sha256']
    gt = package_member(index['evaluator_gt_manifest'])
    gt_manifest = Path(gt['path'])
    gt_labels = json.loads(gt_manifest.read_bytes())['ground_truth']
    gt_member = str(Path(index['evaluator_gt_manifest']).parent/gt_labels['path'])
    if package_member(gt_member)['sha256'] != gt_labels['sha256']:
        raise ValueError('staged train labels differ from the evaluation manifest')
    checkpoint_bindings, seed_inputs, admissions = {}, {}, {}
    for seed in SEEDS:
        group = str(seed)
        row = rows[group]
        cache = relocate(cache_root, dict(path=row['cache']+'/manifest.json', sha256=row['cache_manifest_sha256']))
        if cache['sha256'] != cache_pins[row['cache']]:
            raise ValueError(f'train cache pin differs for seed {seed}')
        checkpoint = relocate(model_root, dict(path=f'models/{seed}/checkpoint.json', sha256=row['checkpoint_sha256']))
        manifest = json.loads(Path(checkpoint['path']).read_bytes())
        if manifest['seed'] != seed or manifest['data_split'] != 'train' or manifest['fixture']:
            raise ValueError(f'train model protocol differs for seed {seed}')
        weights = manifest['weights']
        relocate(model_root, dict(path=f"models/{seed}/{weights['path']}", sha256=weights['sha256']))
        relative_admission = index['nominal_admissions'][group]
        admission = json.loads(Path(package_member(relative_admission)['path']).read_bytes())
        admissions[group] = {key: relocate(inputs, binding) for key, binding in admission.items()}
        seed_inputs[group] = dict(cache_manifest=cache, schedule=relocate(inputs, row['schedule']), gt_manifest=gt)
        checkpoint_bindings[group] = checkpoint

    candidates = []
    for name, record in index['candidates'].items():
        configuration = relocate(inputs, record)
        candidate = dict(name=name, configuration=configuration)
        if json.loads(Path(configuration['path']).read_bytes())['method'] != 'geometry':
            candidate['checkpoints'] = checkpoint_bindings
        candidates.append(candidate)
    output = fresh_directory(output)
    for seed, content in admissions.items():
        path = output/f'nominal-{seed}.json'
        write(path, content)
        seed_inputs[seed]['nominal_admission'] = local_binding(path)
    spec = dict(protocol=index['protocol'], fixture=False, seeds=list(SEEDS), objective='HOTA',
                measurement_only=True, repetitions_per_seed=3, seed_inputs=seed_inputs,
                environment_lock=environment_lock, v2v_ci_reference=ci_reference, candidates=candidates)
    if gpu_runtime is not None:
        spec['GPU_runtime'] = gpu_runtime
    plan = plan_scan(spec, output/'plan')
    print('V2V_RESOURCE_MEASUREMENT_PLAN', delay, len(plan['jobs']), output/'plan/plan.json', flush=True)
    return plan


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ('inputs', 'cache-root', 'model-root', 'output'):
        cli.add_argument('--'+option, type=Path, required=True)
    cli.add_argument('--delay', type=int, choices=(0, 100000, 200000), required=True)
    for name in ('input-package', 'environment-lock', 'ci-reference', 'gpu-runtime'):
        cli.add_argument('--'+name, type=Path, required=name!='gpu-runtime')
        cli.add_argument('--'+name+'-sha256', required=name!='gpu-runtime')
    args = vars(cli.parse_args())
    for name in ('input_package', 'environment_lock', 'ci_reference', 'gpu_runtime'):
        path, pin = args[name], args.pop(name+'_sha256')
        if bool(path) != bool(pin):
            cli.error(name.replace('_', '-') + ' requires a path and a SHA-256')
        args[name] = dict(path=str(path.resolve(strict=True)), sha256=pin) if path else None
    compile_measurement(**args)
