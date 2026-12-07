"""Snapshot storage software controls; no model, search, target, or replay run."""
import ast
import copy
import hashlib
import json
import sqlite3
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


def method(path):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_snapshot')
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_snapshot']


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class CountReads:
    def __init__(self, db):
        self.db = db
        self.rows = 0
        self.queries = []

    def execute(self, sql, args=()):
        self.queries.append(sql)
        for row in self.db.execute(sql, args):
            self.rows += 1
            yield row


def main():
    pins = json.loads((HERE / 'source-binding.json').read_text())
    for path, digest in pins['source_dependencies'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    assert hashlib.sha256((HERE / 'exclusive_teacher_probe_witness.py').read_bytes()).hexdigest() == pins['candidate_sha256']
    old = method(HERE / 'original_exclusive_teacher.py')
    new = method(HERE / 'exclusive_teacher_probe_witness.py')
    db = sqlite3.connect(':memory:')
    db.executescript('''CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent,depth,choice,root,previous_root,jumps,sha);
        CREATE TABLE observations(i INTEGER PRIMARY KEY,source,frame);
        CREATE TABLE potentials(i,p,w);''')
    # Deliberately synthetic storage rows, not valid scientific search output.
    db.executemany('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',
                   ((i, max(0, i-1), i, -1, i, None, b'[]', str(i)) for i in range(5000)))
    db.executemany('INSERT INTO observations VALUES(?,?,?)', ((i, i % 2, str(i)) for i in range(32)))
    db.executemany('INSERT INTO potentials VALUES(?,?,?)', ((i, -1, float(i)) for i in range(32)))
    db.commit()
    reads = CountReads(db)
    kernel = types.SimpleNamespace(db=reads, prefix_count=5000, n=32, sequence_id='storage-fixture',
                                   revision=2, active={1}, frontier={2})
    base = old(None, kernel)
    assert canonical(new(None, kernel)) == canonical(base)
    checks = ['uncached_snapshot_matches_original']
    measurements = []
    for choice in (-1, 3):
        # Each retry obtains a new base; identical SQLite row IDs reused after
        # rollback must never reuse the earlier trial's prefix payload.
        base = new(None, kernel)
        preserved = copy.deepcopy(base)
        db.execute('SAVEPOINT probe')
        db.execute('INSERT INTO prefixes VALUES(5000,4999,32,?,0,NULL,?,?)', (choice, b'[4999]', str(choice)))
        kernel.prefix_count += 1
        kernel.active, kernel.frontier = {5000}, {3}
        reads.rows = 0
        expected = old(None, kernel)
        old_rows = reads.rows
        reads.rows = 0
        actual = new(None, kernel, probe_base=base)
        new_rows = reads.rows
        assert canonical(expected) == canonical(actual)
        assert base == preserved
        assert actual['prefixes'][-1][3] == choice
        measurements.append(dict(original_SQL_rows=old_rows, candidate_SQL_rows=new_rows,
                                 output_sha256=hashlib.sha256(canonical(actual)).hexdigest()))
        db.execute('ROLLBACK TO probe')
        db.execute('RELEASE probe')
        kernel.prefix_count -= 1
        kernel.active, kernel.frontier = {1}, {2}
        assert canonical(old(None, kernel)) == canonical(new(None, kernel))
    checks += ['append_only_after_snapshot_exact_bytes', 'base_not_mutated',
               'rollback_row_id_reuse_has_no_stale_prefix', 'uncached_postrollback_snapshot_matches']
    base = old(None, kernel)
    assert canonical(old(None, kernel)) == canonical(new(None, kernel, probe_base=base))
    checks.append('no_new_prefixes_preserves_dynamic_sets')
    for field, value in [('revision', 9), ('n', 33), ('sequence_id', 'wrong'), ('prefix_count', 4999)]:
        prior = getattr(kernel, field)
        setattr(kernel, field, value)
        try:
            new(None, kernel, probe_base=base)
        except ValueError:
            checks.append('reject_changed_' + field)
        else:
            raise AssertionError(field)
        finally:
            setattr(kernel, field, prior)
    kernel.prefix_count += 1
    try:
        new(None, kernel, probe_base=base)
    except ValueError:
        checks.append('reject_missing_appended_SQL_row')
    else:
        raise AssertionError('missing row accepted')
    finally:
        kernel.prefix_count -= 1
    db.close()
    result = dict(checks=checks, measured_storage_reads=measurements,
                  source_binding_sha256=hashlib.sha256((HERE / 'source-binding.json').read_bytes()).hexdigest(),
                  scope='synthetic SQLite storage controls only; no scientific recomputation or timing claim',
                  whole_event_witness_target_action_output_parity=False,
                  append_only_executor_dependency_requires_full_runtime_validation=True,
                  teacher_modified=False, deployment_ready=False)
    with (HERE / 'storage-controls.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
