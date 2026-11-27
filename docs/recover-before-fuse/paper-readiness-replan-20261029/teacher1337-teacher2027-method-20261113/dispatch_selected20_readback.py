"""Submit the independent archive reader after the producer publishes all outputs."""

import argparse
import json
from pathlib import Path

from clearml import Task

from readback_selected20 import PRODUCER, verify_producer


PROJECT = 'Thesis/Recover-Before-Fuse/Diagnostics'
NAME = 'teacher1337 selected20 independent full archive readback'
FAILED_BEFORE_ARCHIVE_READ = {
    'f16e3fe0ef0c4b2a926eb37749405328',
    'a50f25d7d40f45b495b25548f4876e89',
}
IMAGE = (
    'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@'
    'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
)
ARTIFACTS = {'receipt', 'exclusive-source-manifest', *(f'replay-rank{i}' for i in range(4))}


def create_script_task(name, entry, source, packages, output_uri):
    compile(source, entry, 'exec')
    task = Task.create(project_name=PROJECT, task_name=name, task_type=Task.TaskTypes.data_processing)
    task.set_script(repository='', working_dir='.', entry_point=entry, diff=source, binary='python')
    task.set_packages(packages)
    task.set_base_docker(
        docker_image=IMAGE,
        docker_arguments='-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081',
    )
    task.output_uri = output_uri
    task.reload()
    script = task.data.script
    if (script.repository or script.entry_point != entry or script.working_dir != '.'
            or script.diff != source or task.output_uri != output_uri):
        raise RuntimeError(f'ClearML worker entrypoint or output configuration differs for task {task.id}')
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue-id', required=True)
    args = parser.parse_args()

    producer = Task.get_task(task_id=PRODUCER)
    if str(producer.status) != 'completed' or not ARTIFACTS.issubset(producer.artifacts):
        raise SystemExit('Readback requires the completed producer and all six registered artifacts.')
    for key in ARTIFACTS:
        artifact = producer.artifacts[key]
        if not artifact.size or not artifact.hash or not artifact.url:
            raise SystemExit(f'Incomplete artifact registration: {key}')

    name = NAME + ' (verified runtime plan)'
    existing = []
    for task in Task.get_tasks(project_name=PROJECT, task_name=NAME):
        if not task.name.startswith(NAME):
            continue
        if task.id in FAILED_BEFORE_ARCHIVE_READ and str(task.status) == 'failed' and not task.artifacts:
            continue
        existing.append(task)
    if existing:
        print(json.dumps({'existing_readback_tasks': [
            {'id': task.id, 'status': str(task.status)} for task in existing
        ]}))
        return

    verify_producer(producer)
    script = Path(__file__).with_name('readback_selected20.py')
    task = create_script_task(name, script.name, script.read_text(),
                              ['clearml==2.1.5', 'requests'], producer.output_uri)
    print(json.dumps({'created_readback_task': task.id}), flush=True)
    Task.enqueue(task, queue_id=args.queue_id)
    task.reload()
    print(json.dumps({'readback_task': task.id, 'status': str(task.status)}))


if __name__ == '__main__':
    main()
