"""Verify candidate training artifacts and bind the three native model checkpoints."""
import json
from pathlib import Path

from collect_native_clearml import CoverageReader, OUT, metadata_for
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

ROOT = Path(__file__).resolve().parent
SEEDS = (1337, 2027, 3407)
PARENT = 'd6c93b6f6e8b429aaed97db6c44eefc4'

WORKER = """
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from clearml import StorageManager, Task

CASES = [1337, 2027, 3407]
PARALLEL_UNITS = [1337, 2027, 3407]
INPUT = __INPUT__
OVERRIDES = __OVERRIDES__


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(record):
    asset = Task.get_task(task_id=record['task']).artifacts[record['key']]
    uri = urlsplit(asset.url)
    assert uri.scheme == 'http' and uri.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
    assert (asset.hash, asset.size) == (record['sha256'], record['bytes'])
    path = Path(StorageManager.get_local_copy(
        uri._replace(netloc='10.100.34.118:8081').geturl(), extract_archive=False))
    assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256']
    return path


def run(seed):
    root = Path(os.environ['PAIR_BIND_ROOT'])
    folder = root / f'bind-{seed}'
    folder.mkdir()
    with tarfile.open(download(INPUT['candidates'][seed])) as tar:
        tar.extractall(folder, filter='data')
    data = folder / 'model'
    receipt = data / 'training-receipt.json'
    record = json.loads(receipt.read_bytes())
    assert record['seed'] == seed and record['official_test_read'] is False
    spec = json.loads((root/'inputs.json').read_bytes())[CASES.index(seed) * 3]
    print(f'PAIR_BIND_STEP {seed} 1 2 {os.getpid()}', flush=True)
    flags = dict(training=data, training_sha256=sha(receipt),
                 cache=root/spec['cache'], cache_sha256=spec['cache_sha256'],
                 calibration=root/spec['calibration'], calibration_sha256=spec['calibration_sha256'],
                 calibration_receipt=root/spec['receipt'], calibration_receipt_sha256=spec['receipt_sha256'])
    command = [sys.executable, '-m', 'tools.event_track_v2x.bind_v2v4real_native_pair']
    for key, value in flags.items():
        command.extend(['--'+key.replace('_','-'), str(value)])
    subprocess.run(command, cwd=root, check=True)
    binding = data / 'pair-checkpoint.json'
    proof = dict(seed=seed, candidate=INPUT['candidates'][seed], checkpoint_sha256=sha(binding),
                 weights_sha256=sha(data/'weights.pt'), train_receipt_sha256=sha(receipt),
                 optimizer_steps=record['optimizer_steps'], best_epoch=record['best_epoch'],
                 official_test_cache_sha256=spec['cache_sha256'], calibration_sha256=spec['calibration_sha256'],
                 calibration_receipt_sha256=spec['receipt_sha256'])
    (data/'binding-receipt.json').write_text(json.dumps(proof, indent=2))
    archive = folder / f'pair-bound-{seed}.tar.gz'
    with tarfile.open(archive, mode='w:gz') as tar:
        tar.add(data, arcname='model')
    print(f'PAIR_BIND_STEP {seed} 2 2', flush=True)
    return seed, archive


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Training', task_name='V2V native pair checkpoint binding',
                     auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-pair-binding-') as tmp:
        root = Path(tmp)
        with tarfile.open(download(INPUT['native_assets'])) as tar:
            tar.extractall(root, filter='data')
        for name, content in OVERRIDES.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography'], check=True)
        os.environ['PAIR_BIND_ROOT'] = str(root)
        os.environ['PYTHONPATH'] = str(root)
        failed = []
        with ProcessPoolExecutor(3) as pool:
            futures = {pool.submit(run, seed): seed for seed in CASES}
            for future in as_completed(futures):
                try:
                    seed, archive = future.result()
                    assert task.upload_artifact(f'pair-bound-{seed}', archive, wait_on_upload=True)
                    print(f'PAIR_BIND_COMPLETE {seed}', flush=True)
                except Exception as exc:
                    failed.append(futures[future])
                    print(f'PAIR_BIND_FAILED {futures[future]} {exc!r}', flush=True)
        if failed:
            raise RuntimeError(f'binding failed for {failed}')
    task.close()
"""


def asset(task, key):
    record = metadata_for(task, key)
    return dict(task=task['id'], key=key, sha256=record['hash'], bytes=record['content_size'])


def main():
    client = CoverageReader()
    marker = ROOT / 'pair-training-dispatch.json'
    training = client._api('tasks.get_by_id', {'task': json.loads(marker.read_bytes())['task']})['task']
    if training['status'] != 'completed':
        print('pair training status', training['status'])
        return
    parent = client.get_task(PARENT)
    queue, = client._api('queues.get_all', {'name': '^GPU4-2080ti$'})['queues']
    workers = client._api('workers.get_all', {'last_seen': 180})['workers']
    def allocation(worker):
        host, _, devices = worker['id'].partition(':gpu')
        return host, set(devices.split(','))
    active = [allocation(w) for w in workers if w.get('task')]
    idle = []
    for worker in workers:
        host, devices = allocation(worker)
        if (not worker.get('task') and len(devices) == 4 and any(q['id'] == queue['id'] for q in worker['queues'])
                and not any(peer == host and occupied & devices for peer, occupied in active)):
            idle.append(worker['id'])
    if not idle or queue.get('entries'):
        print('waiting for an idle non-overlapping 2080 Ti worker')
        return
    owner = json.loads((OUT/'m1-upload.json').read_bytes())['task']
    inputs = dict(native_assets=asset(client.get_task(owner), 'm1-inputs'),
                  candidates={seed: asset(training, f'native-pair-candidate-{seed}') for seed in SEEDS})
    files = ('tools/event_track_v2x/bind_v2v4real_native_pair.py',
             'transvision/models/event_track_v2x/paper_pair_baselines.py',
             'transvision/models/event_track_v2x/prediction_features.py',
             'transvision/models/event_track_v2x/tracking_v2.py')
    overrides = {f: (ROOT.parents[3] / f).read_text() for f in files}
    program = WORKER.replace('__INPUTS__', repr(inputs)).replace('__INPUT__', repr(inputs)).replace('__OVERRIDES__', repr(overrides))
    job = register_derived_task(client, parent, 'V2V native pair independent checkpoint binding',
                                'native_pair_binding_worker.py', program)
    require_batch(job)
    if job['status'] == 'created':
        client._api('tasks.enqueue', {'task': job['id'], 'queue': queue['id']})
    (ROOT / 'pair-binding-dispatch.json').write_text(json.dumps(dict(task=job['id'], seeds=SEEDS), indent=2))
    print(job['id'], flush=True)


if __name__ == '__main__':
    main()
