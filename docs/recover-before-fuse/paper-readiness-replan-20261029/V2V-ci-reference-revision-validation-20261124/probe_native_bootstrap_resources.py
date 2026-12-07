"""Measure A100 container headroom for the formal native bootstrap batch."""
import argparse
import inspect
import json
from pathlib import Path

from collect_native_clearml import CoverageReader, metadata_for
from dispatch_native_bootstrap_batches import A100, OUTPUT_WITH_M0, PARENT, ROOT
from package_native_bootstrap_worker import sha
from prepare_control_census import enqueue_on_idle_four, register_derived_task, save_once
from quartet_resources import resources


KEY = 'native-bootstrap-worker-resource-probe'
ENTRY = 'native-bootstrap-resource-probe.py'
REGISTERED = 'd21b8812677548b592a0fcb5cda70ea5'
READBACK = ROOT/'native-bootstrap-resource-probe-readback.json'
WORKER = """
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from clearml import Task

{resources}

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    task = Task.init(auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='clearml-native-bootstrap-') as workspace:
        root = Path(workspace)
        cpu, memory = resources()
        disk = shutil.disk_usage(root)
        row = dict(task=task.id, manifest_sha256={manifest!r}, runtime_sha256={runtime!r},
                   cpu_slots=cpu, memory_available_bytes=memory, disk_available_bytes=disk.free,
                   cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], formal_draws_executed=0)
        print('NATIVE_BOOTSTRAP_PROBE',json.dumps(row,sort_keys=True),flush=True)
        output = root/'resources.json'
        output.write_text(json.dumps(row,sort_keys=True)+'\\n')
        if not task.upload_artifact({key!r},output,wait_on_upload=True):
            raise RuntimeError('native bootstrap resource probe upload failed')
    task.close()
"""


def probe_program():
    raw = OUTPUT_WITH_M0.read_bytes()
    manifest, runtime = sha(raw),json.loads(raw)['native_runtime']['sha256']
    code = WORKER.format(resources=inspect.getsource(resources),manifest=manifest,runtime=runtime,key=KEY)
    compile(code,ENTRY,'exec')
    return code,manifest,runtime


def advance(client, *, enqueue=False, task_id=None):
    code,manifest,runtime = probe_program()
    parent = client.get_task(PARENT)
    if parent['status'] != 'completed' or not parent['last_worker'].startswith(A100['GPU4-A100']+':'):
        raise ValueError('native bootstrap probe parent has no completed A100 deployment')
    if task_id is None:
        task = register_derived_task(client,parent,f'V2V native bootstrap resource probe {sha(code.encode())[:12]}',
                                     ENTRY,code)
    else:
        task = client._api('tasks.get_by_id',{'task':task_id})['task']
        if (task['id'] != task_id or task['parent'] != PARENT or task['script']['diff'] != code
                or task['script']['entry_point'] != ENTRY):
            raise ValueError('registered resource probe differs from the expected worker code')
    queue = None
    if enqueue and task['status'] == 'created':
        queue = enqueue_on_idle_four(client,task['id'],pool_hosts=A100)
        task = client._api('tasks.get_by_id',{'task':task['id']})['task']
    status = dict(task=task['id'],status=task['status'],queue=queue,program_sha256=sha(code.encode()))
    if task['status'] == 'completed':
        worker = task['last_worker']
        if worker not in {A100['GPU4-A100']+':gpu0,1,2,3',A100['GPU4-A100']+':gpu4,5,6,7'}:
            raise ValueError('native bootstrap resource probe ran outside the admitted pool')
        meta = metadata_for(task,KEY)
        raw = client.read_artifact(meta)
        row = json.loads(raw)
        if (sha(raw) != meta['hash'] or len(raw) != meta['content_size']
                or (row['task'],row['manifest_sha256'],row['runtime_sha256']) != (task['id'],manifest,runtime)
                or row['cuda_visible_devices'] != '' or row['formal_draws_executed'] != 0
                or any(type(row[field]) is not int or row[field] < 0 for field in
                       ('cpu_slots','memory_available_bytes','disk_available_bytes'))):
            raise ValueError('native bootstrap resource probe readback differs')
        status.update(resources=row,worker=worker,archive_sha256=meta['hash'])
    return status


def watch(client):
    if READBACK.exists():
        return None
    result = advance(client,enqueue=True,task_id=REGISTERED)
    if result['status'] == 'completed':
        save_once(READBACK,(json.dumps(result,indent=2,sort_keys=True)+'\n').encode())
    return result if result['queue'] else None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enqueue',action='store_true')
    args = parser.parse_args()
    print(json.dumps(advance(CoverageReader(),enqueue=args.enqueue),sort_keys=True))
