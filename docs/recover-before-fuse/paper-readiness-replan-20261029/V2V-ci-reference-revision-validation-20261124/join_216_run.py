"""Run the registered strict join in the frozen environment with staged inputs."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys
import tempfile
from types import SimpleNamespace

AUTH = Path('/Volumes/Data/test/recover-before-fuse')
INPUT = Path('/inputs')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, sort_keys=True, indent=2, allow_nan=False)


def run(n):
    assert __debug__ and n in (24, 33) and sys.version_info[:2] == (3, 12)
    import numpy
    import scipy
    assert (numpy.__version__, scipy.__version__) == ('1.26.4', '1.14.1')
    manifest = json.loads((INPUT / f'unit{n}-inputs.json').read_bytes())
    registration = manifest['registration']
    assert registration['unit'] == n
    src = INPUT / f'unit{n}-source.py'
    assert sha(src) == registration['source_sha256']
    tree = ast.parse(src.read_bytes())
    # Keep the registered scientific functions intact. File transport and the
    # ClearML task facade are the only interfaces replaced in this execution.
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
               and any(alias.name == 'requests' for alias in node.names)
               or isinstance(node, ast.ImportFrom) and (node.module or '').startswith('clearml')]
    assert len(imports) == 3
    assert ast.unparse(tree.body[-1]) == "if __name__ == '__main__':\n    main()"
    tree.body = [node for node in tree.body[:-1] if node not in imports]
    refs = {(x['task'], x['key']): x for x in manifest['refs']}
    assert len(refs) == len(manifest['refs']) == 9
    scripts = {tid: (INPUT / f'unit{n}-{tid}-source.py').read_text()
               for tid in manifest['source_tasks']}
    artifacts = {}
    for (tid, key), ref in refs.items():
        p = INPUT / f'unit{n}-{key}.artifact'
        assert p.stat().st_size == ref['bytes'] and sha(p) == ref['sha256']
        artifacts.setdefault(tid, {})[key] = SimpleNamespace(size=ref['bytes'], hash=ref['sha256'])

    class Sources:
        @staticmethod
        def get_task(task_id):
            return SimpleNamespace(id=task_id, artifacts=artifacts.get(task_id, {}),
                                   data=SimpleNamespace(script=SimpleNamespace(diff=scripts.get(task_id))))

    namespace = {'__name__': 'registered_strict_join', 'Task': Sources}
    exec(compile(tree, str(src), 'exec'), namespace)
    assert namespace['REVISION'] == registration['reference_sha256']
    assert namespace['SPECS'][0]['unit'] == n
    assert set(namespace['TASK_PINS'].values()) == {
        hashlib.sha256(s.encode()).hexdigest() for s in scripts.values()}

    def read_registered(ref, dest):
        assert refs[ref['task'], ref['key']] == ref
        src_path = INPUT / f'unit{n}-{ref["key"]}.artifact'
        with src_path.open('rb') as data, dest.open('xb') as out:
            shutil.copyfileobj(data, out, 1024**2)
        assert dest.stat().st_size == ref['bytes'] and sha(dest) == ref['sha256']

    namespace['download_registered'] = read_registered
    cache = Path('/clearml_agent_cache')
    mount = namespace['require_native_production_mount'](cache, Path('/proc/self/mountinfo').read_text())
    assert shutil.disk_usage(cache).free > 454501766510 + 12 * 1024**3
    output = Path('/result')
    allowed = {f'unit{n}-reopened-fresh-state-binding', f'unit{n}-strict-six-check-join', 'strict-join-summary'}

    class Results:
        id = registration['task']

        @staticmethod
        def upload_artifact(name, path, wait_on_upload):
            assert name in allowed and wait_on_upload is True
            with (output / (name + '.json')).open('xb') as f:
                f.write(Path(path).read_bytes())
            return True

    print(f'Unit {n} staged inputs verified', flush=True)
    with tempfile.TemporaryDirectory(prefix=f'v2v-216-unit{n}-', dir=cache) as work:
        namespace['join_available_cases'](Results(), Path(work))
    files = {name + '.json': sha(output / (name + '.json')) for name in sorted(allowed)}
    write_json(output / 'execution.json', {
        'unit': n, 'registered_join_task': registration['task'],
        'registered_source_sha256': sha(src), 'runner_sha256': sha(Path(__file__)),
        'input_manifest_sha256': sha(INPUT / f'unit{n}-inputs.json'), 'files': files,
        'host': sys.argv[2], 'python': sys.version.split()[0], 'numpy': numpy.__version__,
        'scipy': scipy.__version__, 'mount': mount,
    })


if __name__ == '__main__':
    run(int(sys.argv[1]))
