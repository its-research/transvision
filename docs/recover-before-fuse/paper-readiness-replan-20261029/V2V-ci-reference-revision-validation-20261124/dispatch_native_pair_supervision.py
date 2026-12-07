"""Upload the admitted train inputs and dispatch three independent seed processes."""
import json
from pathlib import Path
import time

from collect_native_clearml import OUT, CoverageReader, metadata_for
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

ROOT = Path(__file__).resolve().parent
QUEUE = '5a84454c072349069e7b61af38637c6d'
PARENT = 'd6c93b6f6e8b429aaed97db6c44eefc4'

WORKER = """
import hashlib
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
ASSET = __ASSET__
EXPECTED = __EXPECTED__
SUPERVISION_SOURCE = __SUPERVISION_SOURCE__


def run(seed):
    root = Path(os.environ['PAIR_ROOT'])
    output = root / f'pair-{seed}'
    print(f'PAIR_TARGET_PROCESS {seed} {os.getpid()}', flush=True)
    subprocess.run([sys.executable, '-m', 'tools.event_track_v2x.prepare_v2v4real_pair_supervision',
                    str(root), str(seed), str(output)], check=True, cwd=root)
    archive = root / f'pair-{seed}.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as tar:
        tar.add(output, arcname='supervision')
    return seed, archive


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference', task_name='V2V native pair target preparation',
                     auto_connect_frameworks=False)
    root = Path(tempfile.mkdtemp(prefix='v2v-pair-train-'))
    uri = urlsplit(Task.get_task(task_id=ASSET).artifacts['pair-train-inputs'].url)
    assert uri.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
    packed = Path(StorageManager.get_local_copy(uri._replace(netloc='10.100.34.118:8081').geturl(), extract_archive=False))
    with packed.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == EXPECTED
    with tarfile.open(packed) as tar:
        tar.extractall(root, filter='data')
    (root / 'tools/event_track_v2x/prepare_v2v4real_pair_supervision.py').write_text(SUPERVISION_SOURCE)
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography'], check=True)
    os.environ['PAIR_ROOT'] = str(root)
    os.environ['PYTHONPATH'] = str(root)
    with ProcessPoolExecutor(3) as pool:
        futures = {pool.submit(run, seed): seed for seed in CASES}
        for future in as_completed(futures):
            seed, archive = future.result()
            assert task.upload_artifact(f'pair-targets-{seed}', archive, wait_on_upload=True)
            print(f'PAIR_TARGET_COMPLETE {seed}', flush=True)
    task.close()
"""


def main():
    from clearml import Task
    from clearml.backend_api.session import Session

    archive = OUT / 'native-pair-train-inputs.tar.gz'
    deadline = time.monotonic() + 600
    while not archive.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('pair input packaging did not finish')
        time.sleep(5)
    marker = OUT / 'native-pair-input-upload.json'
    if marker.exists():
        owner = json.loads(marker.read_text())['task']
    else:
        asset = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference', task_name='V2V native pair train inputs',
                          reuse_last_task_id=False, auto_connect_frameworks=False,
                          output_uri=Session.get_files_server_host())
        assert asset.upload_artifact('pair-train-inputs', archive, wait_on_upload=True)
        owner = asset.id
        asset.close()
        marker.write_text(json.dumps(dict(task=owner)))
    c = CoverageReader()
    metadata = metadata_for(c.get_task(owner), 'pair-train-inputs')
    builder = ROOT.parents[3] / 'tools/event_track_v2x/prepare_v2v4real_pair_supervision.py'
    program = (WORKER.replace('__ASSET__', repr(owner))
               .replace('__EXPECTED__', repr(metadata['hash']))
               .replace('__SUPERVISION_SOURCE__', repr(builder.read_text())))
    task = register_derived_task(c, c.get_task(PARENT), 'V2V native frame pair target preparation three seeds',
                                 'native_pair_target_worker.py', program)
    require_batch(task)
    if task['status'] == 'created':
        c._api('tasks.enqueue', {'task': task['id'], 'queue': QUEUE})
    (ROOT / 'pair-target-dispatch.json').write_text(json.dumps(dict(task=task['id'], seeds=[1337, 2027, 3407]), indent=2))
    print(task['id'], flush=True)


if __name__ == '__main__':
    main()
