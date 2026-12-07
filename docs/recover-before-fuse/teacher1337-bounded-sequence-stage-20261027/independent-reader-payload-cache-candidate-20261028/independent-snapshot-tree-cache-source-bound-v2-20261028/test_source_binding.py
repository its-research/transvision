"""Negative controls for synthetic-only snapshot cache source bindings."""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import types

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = BASE / 'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
OUT = HERE / 'source-binding-negative-controls.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def refused(fn):
    try:
        fn()
    except (ValueError, TypeError, RuntimeError, AttributeError):
        return
    raise AssertionError('altered source or runtime binding was accepted')


def main():
    assert not OUT.exists()
    trajectory = load('negative_control_frozen_trajectory', SOURCE)
    candidate = load('negative_control_cache', HERE / 'snapshot_cache.py')
    numeric = trajectory.numeric
    candidate.verify_frozen_numeric(numeric)
    original_snapshot, original_canonical = numeric.snapshot, numeric.canonical
    root = numeric.RootTree
    original_upper, original_atol = root.upper, numeric.ATOL
    original_numeric_file, original_tree_file = numeric.__file__, numeric.tree_module.__file__
    controls = []

    try:
        numeric.snapshot = lambda value: None
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('substituted_snapshot_function')
    finally:
        numeric.snapshot = original_snapshot
    try:
        numeric.canonical = lambda value: b'constant'
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('substituted_canonical_function')
    finally:
        numeric.canonical = original_canonical
    try:
        numeric.ATOL = 1e-7
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('changed_tolerance')
    finally:
        numeric.ATOL = original_atol
    try:
        numeric.RootTree = object
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('substituted_tree_class')
    finally:
        numeric.RootTree = root
    try:
        root.upper = lambda self, handle, count: 0.0
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('substituted_tree_upper')
    finally:
        root.upper = original_upper
    with tempfile.TemporaryDirectory(prefix='synthetic-source-binding-', dir=HERE) as directory:
        fake = Path(directory) / 'fake-source.py'
        fake.write_text('def unrelated(): pass\n')
        try:
            numeric.__file__ = str(fake)
            refused(lambda: candidate.verify_frozen_numeric(numeric))
            controls.append('changed_numeric_source_path')
        finally:
            numeric.__file__ = original_numeric_file
        try:
            numeric.tree_module.__file__ = str(fake)
            refused(lambda: candidate.verify_frozen_numeric(numeric))
            controls.append('changed_tree_source_path')
        finally:
            numeric.tree_module.__file__ = original_tree_file

    source_text = Path(original_numeric_file).read_text()
    optimized = compile(source_text, original_snapshot.__code__.co_filename, 'exec',
                        dont_inherit=True, optimize=1)
    code = next(value for value in optimized.co_consts if isinstance(value, types.CodeType) and value.co_name == 'snapshot')
    try:
        numeric.snapshot = types.FunctionType(code, numeric.__dict__, 'snapshot')
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('assertions_optimized_away')
    finally:
        numeric.snapshot = original_snapshot

    code = original_snapshot.__code__
    values = list(code.co_consts)
    index = values.index('exclusive_raw_kernel_search_snapshot_v1')
    values[index] = 'different-snapshot-recipe'
    try:
        original_snapshot.__code__ = code.replace(co_consts=tuple(values))
        refused(lambda: candidate.verify_frozen_numeric(numeric))
        controls.append('nested_runtime_constant_changed')
    finally:
        original_snapshot.__code__ = code

    try:
        with candidate.installed(numeric):
            numeric.snapshot = lambda value: None
    except RuntimeError:
        controls.append('hook_replaced_during_context')
    else:
        raise AssertionError('hook replacement was not rejected')
    assert numeric.snapshot is original_snapshot and numeric.canonical is original_canonical
    assert numeric.RootTree is root and root.upper is original_upper and numeric.ATOL == original_atol
    candidate.verify_frozen_numeric(numeric)
    assert len(controls) == 10
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'scope': 'synthetic isolated Python process only', 'candidate_sha256': sha(HERE / 'snapshot_cache.py'),
              'frozen_trajectory_sha256': sha(SOURCE), 'negative_controls_rejected': controls,
              'all_original_runtime_bindings_restored': True, 'original_source_files_modified': False,
              'real_sequence_executed': False, 'scientific_acceptance': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'negative_controls': len(controls),
                      'all_restored': True, 'real_sequence_executed': False}))


if __name__ == '__main__':
    main()
