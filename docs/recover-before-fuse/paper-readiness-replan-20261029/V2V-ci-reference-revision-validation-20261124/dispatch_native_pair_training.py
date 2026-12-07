"""Dispatch three candidate models after the complete target preparation is available."""
import argparse
import hashlib
import json
from pathlib import Path

from collect_native_clearml import CoverageReader, OUT, metadata_for
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

ROOT = Path(__file__).resolve().parent
SEEDS = (1337, 2027, 3407)
PARENT = 'd6c93b6f6e8b429aaed97db6c44eefc4'

WORKER = """
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from urllib.parse import urlsplit

from clearml import StorageManager, Task

CASES = [1337, 2027, 3407]
PARALLEL_UNITS = [1337, 2027, 3407]
INPUT = __INPUT__
PARTITION = __PARTITION__
TRAINER = __TRAINER__


def download(owner, key, expected):
    asset = Task.get_task(task_id=owner).artifacts[key]
    if asset.hash != expected:
        raise ValueError('registered artifact hash changed')
    uri = urlsplit(asset.url)
    if uri.netloc not in {'10.100.34.118:8081', '10.100.35.118:8081'}:
        raise ValueError('unrecognized ClearML storage')
    local = Path(StorageManager.get_local_copy(uri._replace(netloc='10.100.34.118:8081').geturl(),
                                               extract_archive=False))
    with local.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
            raise ValueError('training artifact download differs')
    return local


def run(seed, slot):
    root = Path(os.environ['PAIR_ROOT'])
    print(f'PAIR_TRAIN_PROCESS {seed} {os.getpid()} cuda:{slot}', flush=True)
    record = INPUT['targets'][str(seed)]
    local = download(INPUT['targets_task'], record['key'], record['hash'])
    directory = root / str(seed)
    directory.mkdir()
    with tarfile.open(local) as tar:
        tar.extractall(directory, filter='data')
    data = directory / 'supervision'
    manifest = data / 'manifest.json'
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = directory / 'model'
    inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = inherited.split(',')[slot] if inherited else str(slot)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible)
    lineage = directory / 'lineage.json'
    lineage.write_text(json.dumps(INPUT['lineage'][str(seed)]))
    subprocess.run([sys.executable, '-m', 'tools.event_track_v2x.train_v2v4real_native_pair',
                    str(data), expected, str(root / 'partition.json'), str(seed), str(output), '--lineage', str(lineage)], cwd=root,
                   env=env, check=True)
    archive = root / f'native-pair-candidate-{seed}.tar.gz'
    with tarfile.open(archive, mode='w:gz') as tar:
        tar.add(output, arcname='model')
    return seed, archive


if __name__ == '__main__':
    import torch

    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Training', task_name='V2V native pair candidate',
                     auto_connect_frameworks=False)
    if torch.cuda.device_count() < 3:
        raise RuntimeError('three independent seed GPUs required')
    devices = [torch.cuda.get_device_properties(i) for i in range(3)]
    for slot, prop in enumerate(devices):
        device = f'cuda:{slot}'
        x = torch.ones(4, device=device, requires_grad=True)
        x.square().sum().backward()
        assert torch.equal(x.grad, torch.full_like(x, 2))
        print('PAIR_TRAIN_CUDA_PROBE', slot, prop.name, prop.major, prop.minor, flush=True)
    root = Path(tempfile.mkdtemp(prefix='v2v-pair-candidate-'))
    code = download(INPUT['code_task'], 'm1-inputs', INPUT['code_sha256'])
    with tarfile.open(code) as tar:
        members = [m for m in tar if m.name.startswith(('transvision/', 'tools/'))]
        tar.extractall(root, members=members, filter='data')
    path = root / 'tools/event_track_v2x/train_v2v4real_native_pair.py'
    path.write_text(TRAINER)
    (root / 'partition.json').write_text(json.dumps(PARTITION))
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography'], check=True)
    os.environ['PAIR_ROOT'] = str(root)
    os.environ['PYTHONPATH'] = str(root)
    failures = []
    with ProcessPoolExecutor(3) as pool:
        futures = {pool.submit(run, seed, slot): seed for slot, seed in enumerate(CASES)}
        for future in as_completed(futures):
            try:
                seed, archive = future.result()
                assert task.upload_artifact(f'native-pair-candidate-{seed}', archive, wait_on_upload=True)
                print('PAIR_TRAIN_COMPLETE', seed, flush=True)
            except Exception as error:
                failures.append(futures[future])
                print('PAIR_TRAIN_FAILED', futures[future], repr(error), flush=True)
    if failures:
        raise RuntimeError(f'candidate training failed for {failures}')
    task.close()
"""


def train_cache_lineage(seed):
    directory = OUT.parent / 'artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z' / f'train-seed{seed}' / 'cache'
    manifest_bytes = (directory / 'manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['split'] != 'train' or manifest['fixture'] or manifest['frame_count'] != 14210:
        raise ValueError('complete real train cache required')
    features = set()
    detectors = {}
    for frame in manifest['frames']:
        asset = frame['metadata']
        name = Path(asset['path'])
        if name.name != asset['path']:
            raise ValueError('invalid metadata member path')
        raw = (directory / name).read_bytes()
        if len(raw) != asset['bytes'] or hashlib.sha256(raw).hexdigest() != asset['sha256']:
            raise ValueError('train cache metadata differs from manifest')
        record = json.loads(raw)
        if record['dataset_split'] != 'train':
            raise ValueError('unexpected train cache frame split')
        features.add((record['feature_method'], record['feature_checkpoint_sha256'], record['calibration_sha256']))
        detectors.setdefault(record['side'], set()).add(record['detector_checkpoint_sha256'])
    if len(features) != 1 or set(detectors) != {'vehicle-side', 'infrastructure-side'} or any(len(v) != 1 for v in detectors.values()):
        raise ValueError('unexpected train cache detector or embedding lineage')
    method, feature, calibration = next(iter(features))
    return dict(cache_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                calibration_receipt_sha256=manifest['producer']['calibration_receipt_sha256'],
                frozen_cache_identity=dict(feature_method=method, feature_checkpoint_sha256=feature,
                                           calibration_sha256=calibration,
                                           detector_checkpoint_sha256={key: next(iter(value)) for key, value in detectors.items()}))


def main(queue_name="GPU4-A100"):
    registry = ROOT / 'pair-target-dispatch.json'
    if not registry.exists():
        print('waiting for the pair target task registration')
        return
    client = CoverageReader()
    task_id = json.loads(registry.read_bytes())['task']
    task = client._api('tasks.get_by_id', {'task': task_id})['task']
    if task['status'] != 'completed':
        print('pair target task status', task['status'])
        return
    artifact = {}
    for seed in SEEDS:
        key = f'pair-targets-{seed}'
        art = metadata_for(task, key)
        artifact[str(seed)] = dict(key=key, hash=art['hash'])
    queue, = client._api('queues.get_all', {'name': '^' + queue_name + '$'})['queues']
    workers = client._api('workers.get_all', {'last_seen': 180})['workers']
    def slots(worker):
        host, separator, devices = worker['id'].partition(':gpu')
        return host, set(devices.split(',')) if separator else set()

    active = [slots(w) for w in workers if w.get('task')]
    idle = []
    for worker in workers:
        if worker.get('task') or not any(q['id'] == queue['id'] for q in worker['queues']):
            continue
        host, allocated = slots(worker)
        if len(allocated) == 4 and not any(peer == host and allocated & busy for peer, busy in active):
            idle.append(worker['id'])
    if not idle or queue.get('entries'):
        print('waiting for an idle four-GPU listener on', queue_name)
        return
    owner = json.loads((OUT / 'm1-upload.json').read_bytes())['task']
    source = metadata_for(client.get_task(owner), 'm1-inputs')
    inputs = dict(targets_task=task_id, targets=artifact, code_task=owner, code_sha256=source['hash'],
                  lineage={str(seed): train_cache_lineage(seed) for seed in SEEDS})
    source_plan = json.loads((ROOT / 'pair-training-source-plan.json').read_bytes())
    partition = {key: source_plan[key] for key in ('fit_sequences', 'holdout_sequences')}
    recording = source_plan['original_sequence_to_name_group']
    fit, holdout = map(set, (partition['fit_sequences'], partition['holdout_sequences']))
    if (fit & holdout or set(recording) != fit | holdout
            or {recording[scene] for scene in fit} & {recording[scene] for scene in holdout}):
        raise ValueError('train holdout must isolate original recordings')
    fit_recordings = {recording[scene] for scene in fit}
    calibration_assets = json.loads((ROOT / 'pair-native-asset-bindings.json').read_bytes())
    if {row['seed'] for row in calibration_assets} != set(SEEDS):
        raise ValueError('each seed requires a separate verified calibration')
    for row in calibration_assets:
        calibration = inputs['lineage'][str(row['seed'])]
        if (calibration['calibration_receipt_sha256'] != row['calibration_receipt_sha256']
                or calibration['frozen_cache_identity']['calibration_sha256'] != row['calibration_sha256']
                or not set(row['native_calibration']['fit_groups']) <= fit_recordings):
            raise ValueError(f"calibration lineage overlaps holdout or differs for seed {row['seed']}")
    trainer = ROOT.parents[3] / 'tools/event_track_v2x/train_v2v4real_native_pair.py'
    code = (WORKER.replace('__INPUT__', repr(inputs)).replace('__PARTITION__', repr(partition))
            .replace('__TRAINER__', repr(trainer.read_text())))
    registered = register_derived_task(client, client.get_task(PARENT), 'V2V native pair candidate training three seeds',
                                       'native_pair_training_worker.py', code)
    require_batch(registered)
    if registered['status'] == 'created':
        client._api('tasks.enqueue', {'task': registered['id'], 'queue': queue['id']})
    (ROOT / 'pair-training-dispatch.json').write_text(json.dumps(dict(task=registered['id'], seeds=SEEDS, queue=queue['name']), indent=2))
    print(registered['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', choices=('GPU4-A100', 'GPU4-2080ti'), default='GPU4-A100')
    main(parser.parse_args().queue)
