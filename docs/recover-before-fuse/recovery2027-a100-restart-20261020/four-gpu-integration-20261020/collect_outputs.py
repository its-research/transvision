"""Read-only collection of completed four-GPU integration; large files external."""
import argparse
import datetime
import importlib.util
import json
from pathlib import Path
import shutil
from urllib.parse import urlparse

TASK_ID = 'cd4853a74c57448a98ccf72c0a7c4b07'


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    assert output.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse'))
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('transport', here.parent / 'collect_terminal_reference.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = Task.get_task(task_id=TASK_ID)
    assert str(task.status) == 'completed', 'preserve nonterminal or failed task; do not collect as accepted'
    registered = {}
    for artifact in task.data.execution.artifacts:
        row = artifact.to_dict()
        name = row['key']
        assert Path(name).name == name and name not in ('.', '..') and name not in registered
        registered[name] = {key: row[key] for key in ('uri', 'hash', 'content_size')}
    assert {'receipt', *(f'replay-rank{i}' for i in range(4))} <= registered.keys()
    plan = json.loads((here / 'plan.json').read_text())
    downloads = dict(registered)
    for name, item in [('events.json', plan['events']), *[(f'forward-{i}.jsonl', item) for i, item in enumerate(plan['forward_outputs'])]]:
        parent = Task.get_task(task_id=item['task'])
        artifact = parent.artifacts[item['key']]
        assert artifact.hash == item['sha256'] and artifact.size == item['bytes']
        assert name not in downloads
        downloads[name] = {'uri': artifact.url, 'hash': artifact.hash, 'content_size': artifact.size}
    assert shutil.disk_usage(output.parent).free > sum(row['content_size'] for row in downloads.values()) + 8 * 1024**3
    output.mkdir(exist_ok=False)
    (output / 'manifest.json').write_text(json.dumps(registered, indent=2) + '\n')
    receipt = {'task_id': TASK_ID, 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'downloads': {}, 'scientific_acceptance': False}
    session = Session()
    with requests.Session() as http:
        http.headers.update(session.add_auth_headers({}))
        for name, row in downloads.items():
            assert urlparse(row['uri']).hostname in ('10.100.34.118', 'minio.zhht.ai.com')
            receipt['downloads'][name] = module.download(http, row['uri'], output / name, row['hash'], row['content_size'])
            (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    task.reload()
    assert str(task.status) == 'completed'
    current = {a.key: {k: a.to_dict()[k] for k in ('uri', 'hash', 'content_size')} for a in task.data.execution.artifacts}
    assert current == registered, 'artifact registration changed during readback'
    receipt['full_byte_readback_complete'] = True
    (output / 'download-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'full_byte_readback_complete': True, 'numeric_verification_pending': True}))


if __name__ == '__main__':
    main()
