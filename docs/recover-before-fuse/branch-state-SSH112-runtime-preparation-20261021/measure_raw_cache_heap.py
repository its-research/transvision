"""Frozen-object capacity measurement only; no tracker or CUDA execution."""
import ast
from dataclasses import dataclass
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sqlite3
import sys
import tarfile


def heap(value):
    pending, seen, total = [value], set(), 0
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        total += sys.getsizeof(item)
        if isinstance(item, dict):
            pending.extend(item.keys()); pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        elif hasattr(item, '__dict__'):
            pending.append(vars(item))
    return total


def main():
    assert sys.version_info[:2] == (3, 12), 'Use the pinned target Python'
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'
    assert os.environ.get('OMP_NUM_THREADS') == '1'
    import numpy as np
    assert np.__version__ == '1.26.4'
    root = Path('/home/lbin/rbf-branch-state-authorized-20261021')
    data = (root / 'manifest').read_bytes()
    assert hashlib.sha256(data).hexdigest() == 'ce8bf75c2b1c29aba37088aac6f286487097d8026a32ce3a5d718cc1d1313213'
    manifest = json.loads(data)
    selected = [('identity_forest.py', 'IdentityNode'), ('recoverable_states.py', '_state'),
                ('forest_tracking.py', 'RawIdentityDetection'), ('persistent_forest.py', '_raw')]
    namespace = {'dataclass': dataclass, 'np': np, 'math': math, 'json': json}
    source_pins = {}
    with tarfile.open(root / 'inputs', 'r:gz') as archive:
        for filename, symbol in selected:
            name = 'execution/transvision/models/event_track_v2x/' + filename
            body = archive.extractfile(name).read()
            pin = hashlib.sha256(body).hexdigest()
            assert manifest['files'][name] == {'bytes': len(body), 'sha256': pin}
            source_pins[name] = pin
            nodes = [n for n in ast.parse(body).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == symbol]
            assert len(nodes) == 1
            module = ast.Module(body=nodes, type_ignores=[])
            exec(compile(module, name, 'exec'), namespace)
    database = root / 'capacity-readonly/reference.sqlite'
    digest = hashlib.sha256()
    with database.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    assert digest.hexdigest() == 'c6fd79ebe28ba06050c68b2fc1694b55b516e59dfe4926e47468820496f22b80'
    db = sqlite3.connect('file:' + str(database) + '?mode=ro&immutable=1', uri=True)
    sizes = []
    for raw, in db.execute('SELECT raw FROM observations ORDER BY i'):
        obj = namespace['_raw'](raw)
        assert isinstance(obj.features, tuple) and isinstance(obj.mean, tuple)
        assert isinstance(obj.covariance, tuple)
        sizes.append(heap(obj))
    assert len(sizes) == 7573
    # Size each object independently: shared scalar objects may be double-counted.
    report = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'python': sys.version, 'numpy': np.__version__, 'source_pins': source_pins,
              'observations': len(sizes), 'maximum_object_heap_bytes': max(sizes),
              '4096_objects_conservative_sum_bytes': 4096 * max(sizes),
              'scope': 'Observation objects only; excludes cache keys/container, allocator, runtime and transient construction',
              'workload_resource_admitted': False, 'scientific_acceptance': False}
    print(json.dumps(report))


if __name__ == '__main__':
    main()
