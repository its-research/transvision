"""Software controls only; never open a real sequence or run a model."""
import ast
import datetime
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import types

import capacity_observer as candidate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'full-unit4-retry-preparation/local-overlay-source-check-v1/runtime/transvision/models/event_track_v2x'
OUT = HERE / 'software-control-output'


def selected_class(name, source, methods):
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    node.bases = []
    node.decorator_list = []
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    module = ast.Module(body=[node], type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), namespace)
    return namespace[name]


def fixture():
    # All six installed functions are extracted without edits from SHA-pinned
    # source. Only _storage_counts runs against this tiny synthetic database.
    cls = selected_class('PersistentComponentTracker', ROOT / 'persistent_component_tracking.py',
                         {'step', '_component_inference', '_storage_counts'})
    store_cls = selected_class('PersistentComponentStore', ROOT / 'persistent_component_store.py',
                               {'live', 'append_partition', 'create_kernel', 'activate_kernel'})
    tracker = cls.__new__(cls)
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE component_catalog(component INTEGER PRIMARY KEY,live INTEGER);
    INSERT INTO component_catalog VALUES(1,1),(2,0);
    CREATE TABLE component_members(component INTEGER,local_i INTEGER,global_i INTEGER);
    INSERT INTO component_members VALUES(1,0,0),(2,0,0);
    CREATE TABLE pc1_prefixes(h INTEGER PRIMARY KEY);
    INSERT INTO pc1_prefixes VALUES(0),(1);
    CREATE TABLE pc2_prefixes(h INTEGER PRIMARY KEY);
    INSERT INTO pc2_prefixes VALUES(0),(1),(2);''')
    tracker.db = db
    tracker.config = types.SimpleNamespace(max_total_prefix_nodes=5, max_total_frontier=2)
    tracker.kernels = {1: types.SimpleNamespace(frontier={0, 1})}
    tracker.store = store_cls.__new__(store_cls)
    tracker.store.db = db
    return tracker


def rejected(operation, exception=ValueError):
    try:
        operation()
    except exception:
        return True
    raise AssertionError('expected rejection')


def main():
    assert not OUT.exists()
    candidate.verify_sources(ROOT)
    OUT.mkdir()
    controls = []
    def passed(name):
        controls.append(dict(name=name, passed=True))

    tracker = fixture()
    original = tracker._storage_counts.__func__
    assert tracker._storage_counts() == (5, 2)
    passed('unmodified frozen guard accepts exact prefix and frontier limits')
    writes = []
    tracker.db.set_trace_callback(writes.append)
    rng = random.getstate()
    with candidate.CapacityObserver(tracker, OUT / 'at-cap.jsonl', ROOT) as watch:
        assert tracker._storage_counts() == (5, 2)
        assert candidate.snapshot(tracker)['total_prefix_rows'] == 5
        assert random.getstate() == rng
        passed('guard return and random state preserved')
        rejected(lambda: candidate.CapacityObserver(tracker, OUT / 'nested.jsonl', ROOT).__enter__())
        passed('nested observer rejected before writing trace')
    assert watch.complete_observation and tracker._storage_counts.__func__ is original
    assert not any(n in vars(tracker) for n in ('step', '_component_inference', '_storage_counts'))
    assert not any(n in vars(tracker.store) for n in ('append_partition', 'create_kernel', 'activate_kernel'))
    passed('all six instance bindings restored on exit')
    assert all(sql.lstrip().upper().startswith('SELECT') for sql in writes)
    passed('observer and frozen guard issue SELECT only')
    rows = [json.loads(line) for line in (OUT / 'at-cap.jsonl').read_text().splitlines()]
    assert next(r for r in rows if r['phase']=='_storage_counts:after')['extra']['original_return'] == [5, 2]
    assert next(r for r in rows if r['phase']=='_storage_counts:before')['snapshot']['components'][1]['prefix_rows'] == 3
    passed('archived namespace remains counted and original return recorded')

    tracker.db.execute('BEGIN')
    tracker.db.execute('INSERT INTO pc1_prefixes VALUES(2)')
    expected_message = 'shared component prefix/frontier capacity exhausted; transaction not committed'
    try:
        with candidate.CapacityObserver(tracker, OUT / 'before-rollback.jsonl', ROOT) as watch:
            tracker._storage_counts()
    except ValueError as error:
        assert str(error) == expected_message
    else:
        raise AssertionError('frozen guard must reject prefix overflow')
    assert tracker.db.in_transaction
    passed('prefix guard exception propagated without commit or rollback')
    tracker.db.rollback()
    assert tracker._storage_counts() == (5, 2)
    rows = [json.loads(line) for line in (OUT / 'before-rollback.jsonl').read_text().splitlines()]
    error = next(r for r in rows if r['phase']=='_storage_counts:exception')
    assert error['snapshot']['in_transaction'] and error['snapshot']['total_prefix_rows'] == 6
    assert error['snapshot']['prefix_over_limit'] is True and error['snapshot']['frontier_over_limit'] is False
    assert watch.complete_observation
    passed('uncommitted overflow counts survive caller rollback in separate trace')

    tracker.kernels[1].frontier.add(2)
    rejected(lambda: tracker._storage_counts())
    with candidate.CapacityObserver(tracker, OUT / 'frontier-overflow.jsonl', ROOT):
        rejected(lambda: tracker._storage_counts())
    row = next(json.loads(x) for x in (OUT / 'frontier-overflow.jsonl').read_text().splitlines()
               if json.loads(x)['phase']=='_storage_counts:exception')
    assert row['snapshot']['frontier_over_limit'] is True and row['snapshot']['prefix_over_limit'] is False
    passed('frontier overflow distinguished from prefix overflow')
    tracker.kernels[1].frontier.remove(2)

    saved = tracker.kernels.pop(1)
    assert candidate.snapshot(tracker)['total_live_frontier'] is None
    tracker.kernels[1] = saved
    passed('unloaded live kernel reported unknown rather than zero')
    tracker.db.execute('DROP TABLE pc2_prefixes')
    assert candidate.snapshot(tracker)['total_prefix_rows'] is None
    passed('not-yet-created namespace reported incomplete rather than zero')
    tracker.db.close()

    tracker = fixture()
    sink_error = OSError('synthetic sink failure')
    class BrokenSink:
        closed = False
        def write(self, value):
            raise sink_error
        def flush(self):
            pass
    watch = candidate.CapacityObserver(tracker, OUT / 'unused.jsonl', ROOT)
    watch.stream = BrokenSink()
    method = tracker._storage_counts
    watch._wrap(tracker, '_storage_counts', method)
    assert tracker._storage_counts() == (5, 2) and watch.errors
    assert not watch.complete_observation
    watch._restore()
    passed('trace write failure cannot change numeric return and invalidates diagnostic')

    sentinel = RuntimeError('original exception identity')
    class Toy:
        def step(self, value, *, event_id):
            assert value is argument
            raise sentinel
    argument = object()
    toy = Toy()
    watch = candidate.CapacityObserver(tracker, OUT / 'identity.jsonl', ROOT)
    watch.stream = watch.output.open('x')
    watch._wrap(toy, 'step', toy.step)
    try:
        toy.step(argument, event_id='synthetic:one')
    except RuntimeError as actual:
        assert actual is sentinel
    else:
        raise AssertionError('original error lost')
    watch._restore(); watch.stream.close()
    rows = [json.loads(x) for x in watch.output.read_text().splitlines()]
    assert {row['event_id'] for row in rows} == {'synthetic:one'} and watch.event_id is None
    passed('argument and original exception object preserved with event correlation')
    rejected(lambda: candidate.CapacityObserver(tracker, OUT / 'at-cap.jsonl', ROOT).__enter__(), FileExistsError)
    assert not any(n in vars(tracker) for n in ('step', '_storage_counts'))
    passed('existing trace cannot be overwritten and rejection leaves methods intact')

    changed = OUT / 'changed-source'; changed.mkdir()
    for name in candidate.SOURCE_PINS:
        (changed / name).write_bytes((ROOT / name).read_bytes())
    with (changed / 'persistent_component_store.py').open('ab') as stream:
        stream.write(b'\n# synthetic source mutation\n')
    rejected(lambda: candidate.CapacityObserver(tracker, OUT / 'rejected.jsonl', changed))
    passed('changed frozen source rejected before installation')
    candidate.verify_sources(ROOT)
    passed('three original source files unchanged after controls')

    fn = tracker._storage_counts
    tracker._storage_counts = types.MethodType(lambda self: (0, 0), tracker)
    rejected(lambda: candidate.CapacityObserver(tracker, OUT / 'patched-method.jsonl', ROOT).__enter__())
    del tracker._storage_counts
    assert tracker._storage_counts.__func__ is fn.__func__
    passed('prepatched runtime instance rejected')
    other = fixture()
    with candidate.CapacityObserver(tracker, OUT / 'single-instance.jsonl', ROOT):
        assert '_storage_counts' not in vars(other) and other._storage_counts() == (5, 2)
    passed('other tracker instances and class methods untouched')
    tracker.db.close(); other.db.close()
    report = dict(at=datetime.datetime.now().astimezone().isoformat(), controls=controls,
                  checks=len(controls), passed=all(c['passed'] for c in controls),
                  candidate_sha256=candidate.sha_file(HERE/'capacity_observer.py'),
                  frozen_sources=candidate.SOURCE_PINS,
                  test_scope='AST-identical frozen guard on tiny synthetic SQLite fixtures; no sequence, scorer or model executed',
                  actual_failed_event_replayed=False, diagnostic_runtime_qualified=False,
                  complete_unit_accepted=False, frozen_budget_unchanged=True)
    with (HERE/'software-controls.json').open('x') as stream:
        json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(checks=len(controls), passed=report['passed'], actual_failed_event_replayed=False)))


if __name__ == '__main__':
    main()
