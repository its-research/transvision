"""Run unit 53's registered numerical checks against verified local inputs."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

INPUTS = Path('/inputs')
RESULTS = Path('/result')
UNIT = 53
ATTEMPT = 'ssh216-unit53-ci-steps8-20261126'
SOURCES = {'import requests', 'from clearml import Task',
           'from clearml.backend_api.session import Session'}


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write_json(name, data):
    with (RESULTS / name).open('x') as out:
        json.dump(data, out, indent=2, sort_keys=True, allow_nan=False)


def run():
    assert __debug__ and sys.version_info[:2] == (3, 12)
    staged = json.loads((INPUTS / 'stage.json').read_bytes())
    assert staged['registration']['units'] == [UNIT]
    source = INPUTS / 'registered-source.py'
    assert sha(source) == staged['registration']['source_sha256']
    node = ast.parse(source.read_bytes())
    imports = [x for x in node.body if isinstance(x, (ast.Import, ast.ImportFrom)) and ast.unparse(x) in SOURCES]
    assert {ast.unparse(x) for x in imports} == SOURCES
    assert ast.unparse(node.body[-1]) == "if __name__ == '__main__':\n    run_resumed()"
    node.body = [x for x in node.body[:-1] if x not in imports]
    refs = staged['refs']
    assert set(refs) == {'archive.tar.gz', 'charges.json', 'sample.json'}
    inputs = {}
    for name, ref in refs.items():
        path = INPUTS / name
        assert path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256']
        inputs[ref['task'], ref['key']] = (path, ref)
    worker = sys.argv[1]
    assert worker == 'ssh216:lbin-LEGION-REN7000K-26IOB'

    class LocalTask:
        id = ATTEMPT

        @staticmethod
        def init():
            return LocalTask()

        @staticmethod
        def get_task(task_id):
            if task_id == ATTEMPT:
                return SimpleNamespace(data=SimpleNamespace(last_worker=worker))
            artifacts = {key: SimpleNamespace(hash=pin['sha256'], size=pin['bytes'])
                         for (tid, key), (path, pin) in inputs.items() if tid == task_id}
            assert artifacts
            return SimpleNamespace(id=task_id, artifacts=artifacts, status='completed')

        @staticmethod
        def upload_artifact(key, path, wait_on_upload):
            assert key in {'resumed-ci-admission', 'unit53-resumed-ci-review',
                           'resumed-ci-admission-log', 'unit53-resumed-ci-review-log'}
            assert wait_on_upload is True
            dest = RESULTS / (key + ('.log' if key.endswith('-log') else '.json'))
            with Path(path).open('rb') as src, dest.open('xb') as output:
                shutil.copyfileobj(src, output)
            print('Saved', key, flush=True)
            return True

        @staticmethod
        def flush(wait_for_uploads):
            assert wait_for_uploads

        @staticmethod
        def mark_completed():
            names = ['resumed-ci-admission.json', 'unit53-resumed-ci-review.json',
                     'steps/parent.jsonl', 'steps/ranks.json', *[f'steps/rank-{n}.jsonl' for n in range(8)]]
            write_json('terminal.json', {
                'attempt': ATTEMPT, 'worker': worker, 'unit': UNIT,
                'registered_source_sha256': sha(source),
                'runner_sha256': sha(Path(__file__)),
                'step_sources': {n: sha(INPUTS / n) for n in ('unit53_216_steps.py','unit53_216_steps8.py')},
                'stage_sha256': sha(INPUTS / 'stage.json'),
                'files': {name: sha(RESULTS / name) for name in names},
                'numerical_review_complete': True,
            })

    def checked_download(task, key, pin, dest):
        src, expected = inputs[task.id, key]
        assert all(expected[k] == pin[k] for k in ('bytes', 'sha256'))
        with src.open('rb') as data, dest.open('xb') as out:
            shutil.copyfileobj(data, out, 1024**2)
        assert dest.stat().st_size == pin['bytes'] and sha(dest) == pin['sha256']

    namespace = {'__name__': 'registered_unit53_ci', 'Task': LocalTask}
    exec(compile(node, str(source), 'exec'), namespace)
    assert set(namespace['REVIEWS']) == {'53'}
    spec = namespace['REVIEWS']['53']
    assert spec['charge'] == refs['charges.json']
    assert json.loads(spec['manifest'])['archive'] == refs['archive.tar.gz']
    assert namespace['SAMPLE_TASK'] == refs['sample.json']['task']
    namespace.update(POOLS=(worker,), checked_download=checked_download)
    check = namespace['run_checker']

    def observe_checker(task, args, work, key, publish):
        print('Starting checker', key, flush=True)
        if key == 'unit53-resumed-ci-review':
            args = [INPUTS / 'unit53_216_steps8.py', *args]
        return check(task, args, work, key, publish)

    namespace['run_checker'] = observe_checker
    print('Registered source and staged inputs verified', flush=True)
    namespace['run_resumed']()


if __name__ == '__main__':
    run()
