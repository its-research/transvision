"""Package and enqueue one independent numerical rank after verified readback."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from clearml import Task

from dispatch_selected20_readback import PROJECT, create_script_task
from verify_selected20_sequence import PRODUCER, load_clearml_readback


HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / 'teacher1337-A100-shared-admission-preparation-20261109/shared_source_admission.py'
SHARED_SHA = 'e6c522d222551e2424dfaa56b700046f6a38a3a059e57b44cc1a33b823121bd5'
MODULES = ('numerical_selected20.py', 'readback_selected20.py',
           'verify_selected20_sequence.py', 'verify_factor_rows.py')


def worker_script(readback_task, rank):
    sources = {name: (HERE / name).read_bytes() for name in MODULES}
    sources[SHARED.name] = SHARED.read_bytes()
    if hashlib.sha256(sources[SHARED.name]).hexdigest() != SHARED_SHA:
        raise RuntimeError('Shared input verifier differs from the admitted source')
    files = {}
    for name, source in sources.items():
        compile(source, name, 'exec')
        files[name] = (base64.b64encode(source).decode('ascii'), hashlib.sha256(source).hexdigest())
    arguments = ['--readback-task', readback_task, '--rank', str(rank)]
    return f"""import base64
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

def main():
    with tempfile.TemporaryDirectory(prefix='teacher1337-numerical-code-') as directory:
        for name, (encoded, expected) in {files!r}.items():
            data = base64.b64decode(encoded, validate=True)
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(f'Embedded module digest mismatch: {{name}}')
            (Path(directory) / name).write_bytes(data)
        entry = Path(directory) / 'numerical_selected20.py'
        subprocess.run([sys.executable, '-B', str(entry), *{arguments!r}], check=True)

if __name__ == '__main__':
    main()
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readback-task', required=True)
    parser.add_argument('--rank', required=True, type=int, choices=range(4))
    parser.add_argument('--queue-id', required=True)
    args = parser.parse_args()

    load_clearml_readback(args.readback_task)
    name = f'teacher1337 selected20 independent numerical rank {args.rank}'
    existing = [task for task in Task.get_tasks(project_name=PROJECT, task_name=name) if task.name == name]
    if existing:
        print(json.dumps({'existing_numerical_tasks': [
            {'id': task.id, 'status': str(task.status)} for task in existing
        ]}))
        return
    source = worker_script(args.readback_task, args.rank)
    task = create_script_task(
        name, 'teacher1337_numerical_worker.py', source,
        ['clearml==2.1.5', 'numpy==1.26.4', 'scipy==1.14.1', 'requests'],
        Task.get_task(task_id=PRODUCER).output_uri,
    )
    print(json.dumps({'created_numerical_task': task.id}), flush=True)
    Task.enqueue(task, queue_id=args.queue_id)
    task.reload()
    print(json.dumps({'numerical_task': task.id, 'status': str(task.status)}))


if __name__ == '__main__':
    main()
