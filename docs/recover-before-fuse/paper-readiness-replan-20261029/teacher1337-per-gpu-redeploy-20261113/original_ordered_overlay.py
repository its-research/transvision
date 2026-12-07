"""0008 full original runner with the qualified ordered candidate scheduler.

Linux preparation candidate. Publication, source admission and execution require
the separately bound ClearML contract; importing this module starts nothing.
"""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

RUNNER_SHA = '667a284015c9476ff97e66543529565a6b4e2aa35a5b985a625f2a402b99627c'
POOL_SHA = '31617282a9439c93d955ca36c29cebdb186b3e7c52665a97809c6a1e6ab1c867'
TRAJECTORY_SHA = '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
ADAPTER_SHA = 'f749bb85bfca927f98a6d3eb21421cf02e761797f51a52c127341a6a9728cdf8'
READER_SHA = '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
COMPACT_SHA = 'f83341357f5f03949047b19ec4b2b3f8dd6ed21f19e89e4f17cfd941e84bd990'
DRIVER_SHA = '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
OLD_CALL = 'driver.verify_sequence(database, sealed["decoded_sha256"], refs, admission, progress)'
NEW_CALL = '_ordered_sequence(driver, database, sealed["decoded_sha256"], refs, admission, progress)'


def shape(value):
    return ast.dump(value, include_attributes=False)


def sha(path):
    path = Path(path).absolute()
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('ordinary source required')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def overlay_execute(raw):
    """Change one full-driver call, then independently restore its entire AST."""
    if hashlib.sha256(raw).hexdigest() != RUNNER_SHA:
        raise ValueError('original runner SHA differs')
    tree = ast.parse(raw)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'execute']
    if len(functions) != 1:
        raise ValueError('single original execute required')
    original = functions[0]
    if any(isinstance(n, ast.Name) and n.id == '_ordered_sequence' for n in ast.walk(original)):
        raise ValueError('reserved helper name')
    old, new = (ast.parse(s, mode='eval').body for s in (OLD_CALL, NEW_CALL))

    class Replace(ast.NodeTransformer):
        def __init__(self, before, after):
            self.before, self.after, self.count = before, after, 0

        def visit_Call(self, node):
            if shape(node) == shape(self.before):
                self.count += 1
                return ast.copy_location(copy.deepcopy(self.after), node)
            return self.generic_visit(node)

    change = Replace(old, new)
    candidate = change.visit(copy.deepcopy(original))
    reverse = Replace(new, old)
    restored = reverse.visit(copy.deepcopy(candidate))
    if change.count != 1 or reverse.count != 1 or shape(restored) != shape(original):
        raise ValueError('complete original execution and all assertions must round-trip')
    return ast.fix_missing_locations(candidate)


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)


def bind_sequence(output, source_manifest):
    import ordered_teacher_candidate_pool as pool
    import ordered_teacher_trajectory_adapter as adapter
    import ordered_teacher_result_recording_adapters as recording
    import ordered_teacher_complete_result_stream as streams
    import ordered_teacher_owned_worker_CPU_observation_prepared as observer
    import owned_pool_monitor_integration_prepared as monitor
    import readonly0087_stream_capacity_census_prepared as capacity
    import sqlite3
    for name, pin in source_manifest['files'].items():
        if Path(name).name != name or sha(Path(__file__).parent / name) != pin['sha256']:
            raise ValueError('overlay dependency differs: ' + name)
    if sha(pool.__file__) != POOL_SHA or sha(adapter.__file__) != ADAPTER_SHA:
        raise ValueError('qualified0087 scheduler and adapter required')

    def verify(driver, database, compact_sha, refs, admission, progress):
        if compact_sha != COMPACT_SHA or sha(database) != compact_sha:
            raise ValueError('original0008 compact identity required')
        if sha(driver.__file__) != DRIVER_SHA or sha(refs['trajectory'].__file__) != TRAJECTORY_SHA:
            raise ValueError('frozen full driver and trajectory required')
        if sha(refs['trajectory'].numeric.__file__) != NUMERIC_SHA:
            raise ValueError('frozen independent numeric required')
        # Plain SQLite reads only audit metadata here; never calculate targets.
        with sqlite3.connect(Path(database).as_uri() + '?mode=ro', uri=True) as db:
            meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
            if meta['sequence_id'] != '0008':
                raise ValueError('wrong sequence')
            labels = upper = events = 0
            for ordinal, payload in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
                if ordinal != events:
                    raise ValueError('event order differs')
                audit = json.loads(payload)
                for selection in audit['allocation_trace']:
                    training = selection['allocation_training']
                    for record in training['candidates']:
                        upper += capacity.row_bound(labels, record, training['causal_search_context'], meta['config'])
                        labels += 1
                events += 1
        if events != 196 or labels <= 0:
            raise ValueError('complete196events required')
        # Retain result stream, upload copy, bounded diagnostics and original reserve.
        required = 2 * upper + 1024**3 + 8 * 1024**3
        if shutil.disk_usage(output).free < required:
            raise ValueError('full result retention capacity unavailable')
        save(output / 'ordered-capacity.json', dict(events=events, candidates=labels,
             per_stream_upper_bytes=upper, required_free_bytes=required))
        stream = streams.CompleteResultStream(output / 'ordered-candidates.jsonl')
        parent = refs['trajectory']; original = parent.verify_database
        began = time.monotonic()
        try:
            with observer.capture_pool_factory(pool) as state:
                with monitor.OwnedPoolMonitor(observer, state) as observed:
                    with pool.CandidateVerifierPool(parent.numeric.__file__,
                            '/runtime/compact_teacher_reader.py', READER_SHA,
                            database, compact_sha, '0008', 8) as owner:
                        parent.verify_database = adapter.bind_original(parent, parent.__file__,
                            recording.RecordingPool(owner, stream))
                        result = driver.verify_sequence(database, compact_sha, refs, admission, progress)
            seal = stream.close()
            if seal['complete_candidates'] != labels or result['targets']['labels'] != labels:
                raise ValueError('all original candidates must finish')
            if result['targets']['events'] != 196:
                raise ValueError('all original events must finish')
            if sha(output / 'ordered-candidates.jsonl') != seal['stream_sha256']:
                raise ValueError('complete stream saved SHA differs')
            save(output / 'ordered-execution.json', dict(stream=seal, sequence='0008',
                 events=196, workers=8, wall_seconds=time.monotonic()-began,
                 CPU_observation=observed.report(), original_parent_assertions_retained=True,
                 original_numerical_function_unchanged=True, final_sequence_acceptance=False))
            return result
        finally:
            parent.verify_database = original
            if not stream.closed:
                stream.close()
    return verify


def main():
    if sys.platform != 'linux' or not __debug__:
        raise ValueError('assertions-enabled Linux only')
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--contract-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError('manifest changed')
    manifest = json.loads(args.manifest.read_bytes())
    original = Path('/job/run_first0008_complete_cache_candidate.py')
    function = overlay_execute(original.read_bytes())
    spec = importlib.util.spec_from_file_location('frozen_original0008_runner', original)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    namespace = dict(vars(module))
    namespace['_ordered_sequence'] = bind_sequence(args.output, manifest)
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<ordered0008-full-original>', 'exec'), namespace)
    namespace['execute'](args.contract, args.contract_sha256, args.output)


if __name__ == '__main__':
    main()
