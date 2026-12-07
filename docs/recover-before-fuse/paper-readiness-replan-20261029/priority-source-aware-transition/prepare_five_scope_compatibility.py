"""Prepare and test storage/schema compatibility; do not run a real oracle.

The original structure oracle predates the shared-witness schema. A separately
named derivative admits that one schema value, preserving every other source
byte. The other four oracles remain original. Finite fixture checks and SQL
preparation on one archived database cannot admit any real teacher sequence.
"""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import importlib.util
import json
import shutil
import sqlite3
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'
FIXTURES = BASE / 'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002'
SCOPE_SHA = 'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def ref(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def read_ref(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())


def load(name, record):
    assert ref(record['path']) == record
    assert name not in sys.modules
    spec = importlib.util.spec_from_file_location(name, record['path'])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def derive_structure(original_bytes):
    old = b"'persistent_exclusive_completion_teacher_raw_probe_witness_v1'}"
    new = old[:-1] + b",'" + SCHEMA.encode() + b"'}"
    assert original_bytes.count(old) == 1
    candidate = original_bytes.replace(old, new, 1)
    before, after = ast.parse(original_bytes), ast.parse(candidate)
    matching_sets = [n for n in ast.walk(after) if isinstance(n, ast.Set)
                     and any(isinstance(v, ast.Constant) and v.value == SCHEMA for v in n.elts)]
    assert len(matching_sets) == 1
    values = matching_sets[0].elts
    values[:] = [v for v in values if not (isinstance(v, ast.Constant) and v.value == SCHEMA)]
    assert ast.dump(before, include_attributes=False) == ast.dump(after, include_attributes=False)
    assert candidate.replace(new, old, 1) == original_bytes
    return candidate


def assert_schema_only_copy(original, candidate):
    """The finite control changes the metadata tag, not audit/target values."""
    with sqlite3.connect(original.as_uri() + '?mode=ro', uri=True) as a, \
            sqlite3.connect(candidate.as_uri() + '?mode=ro', uri=True) as b:
        schemas = list(a.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"))
        assert schemas == list(b.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"))
        for table, _ in schemas:
            name = '"' + table.replace('"', '""') + '"'
            left, right = list(a.execute('SELECT * FROM ' + name)), list(b.execute('SELECT * FROM ' + name))
            if table == 'meta':
                left = [r for r in left if r[0] != 'schema']
                right = [r for r in right if r[0] != 'schema']
            assert left == right, table
        assert json.loads(b.execute("SELECT v FROM meta WHERE k='schema'").fetchone()[0]) == SCHEMA


def normalized(result, database_sha):
    result = copy.deepcopy(result)
    if 'database_sha256' in result:
        assert result.pop('database_sha256') == database_sha
    result.pop('elapsed_seconds', None)
    return result


def run_finite_controls(out, oracles, candidate):
    matrix_ref = ref(FIXTURES / 'witness-matrix.json')
    matrix = read_ref(matrix_ref)
    original = load('teacher_structure', oracles['structure'])
    structure = load('five_scope_shared_schema_structure', ref(candidate))
    causal = load('five_scope_original_causal', oracles['causal'])
    fresh = load('five_scope_original_fresh', oracles['fresh_state'])
    action = load('five_scope_original_action', oracles['action'])
    functions = {'structure': structure.audit_database, 'causal': causal.verify_database,
                 'fresh_state': fresh.verify_database, 'action': action.verify_database}
    cases, rejections = [], []
    controls = out / 'finite-controls'
    controls.mkdir()
    for case in matrix['cases']:
        r = case['database']
        source = FIXTURES / 'unpack/case-databases' / r['path']
        identity = ref(source)
        assert identity['sha256'] == r['sha256'] and identity['bytes'] == r['bytes']
        target = controls / r['path']
        shutil.copyfile(source, target)
        with sqlite3.connect(target) as db:
            db.execute("UPDATE meta SET v=? WHERE k='schema'", (json.dumps(SCHEMA).encode(),))
        assert_schema_only_copy(source, target)
        target_ref = ref(target)
        reports = {}
        for name, check in functions.items():
            old_check = original.audit_database if name == 'structure' else check
            baseline = old_check(source, identity['sha256'])
            versioned = check(target, target_ref['sha256'])
            assert normalized(baseline, identity['sha256']) == normalized(versioned, target_ref['sha256'])
            reports[name] = dict(baseline=baseline, schema_candidate=versioned,
                                 all_fields_equal_except_database_identity_and_elapsed=True)
        assert ref(source) == identity and ref(target) == target_ref
        cases.append(dict(key=case['key'], original=identity, candidate=target_ref,
                          database_change='meta.schema only', checks=reports))
    base = Path(cases[0]['candidate']['path'])
    def reject(name, scope, change):
        path = controls / (name + '.sqlite')
        shutil.copyfile(base, path)
        with sqlite3.connect(path) as db:
            change(db)
        identity = ref(path)
        try:
            functions[scope](path, identity['sha256'])
        except (AssertionError, ValueError, KeyError) as error:
            rejections.append(dict(control=name, scope=scope, database=identity,
                                   reason_type=type(error).__name__, reason=str(error)[:400]))
        else:
            raise AssertionError('mutated finite fixture was admitted: ' + name)
        assert ref(path) == identity
    reject('unknown_schema', 'structure', lambda db: db.execute(
        "UPDATE meta SET v=? WHERE k='schema'", (json.dumps('unregistered_schema').encode(),)))
    def weight(db):
        c = db.execute('SELECT component FROM component_catalog ORDER BY component').fetchone()[0]
        db.execute(f'UPDATE pc{int(c)}_weights SET value=value+0.125')
    reject('changed_prefix_weight', 'structure', weight)
    reject('changed_observation_hash', 'causal', lambda db: db.execute(
        'UPDATE observations SET sha=? WHERE i=0', ('0'*64,)))
    def state(db):
        c = db.execute('SELECT component FROM component_catalog ORDER BY component').fetchone()[0]
        handle, payload = db.execute(f'SELECT h,payload FROM pc{int(c)}_states ORDER BY h').fetchone()
        payload = json.loads(payload)
        payload['mean'][0] += .125
        db.execute(f'UPDATE pc{int(c)}_states SET payload=? WHERE h=?', (json.dumps(payload).encode(), handle))
    reject('changed_fresh_mean', 'fresh_state', state)
    def budget(db):
        raw = db.execute('SELECT audit FROM events WHERE ordinal=0').fetchone()[0]
        audit = json.loads(raw)
        audit['action_search_budget'] += 1
        db.execute('UPDATE events SET audit=? WHERE ordinal=0', (json.dumps(audit).encode(),))
    reject('changed_action_budget', 'action', budget)
    assert len(cases) == 3 and len(rejections) == 5
    assert sha(candidate) == ref(candidate)['sha256']
    return dict(matrix=matrix_ref, cases=cases, rejected_mutations=rejections,
                fixture_scope_only=True, cache203_real_context_not_exercised=True)


def sql_templates(path):
    calls = [n for n in ast.walk(ast.parse(Path(path).read_bytes())) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr == 'execute']
    result = []
    for call in calls:
        assert call.args
        query = call.args[0]
        if isinstance(query, ast.Constant):
            assert isinstance(query.value, str)
            template = query.value
        else:
            assert isinstance(query, ast.JoinedStr)
            pieces = []
            for piece in query.values:
                if isinstance(piece, ast.Constant):
                    pieces.append(piece.value)
                else:
                    assert isinstance(piece, ast.FormattedValue) and piece.conversion == -1 and piece.format_spec is None
                    expression = ast.unparse(piece.value)
                    assert expression in ('c', 'self.prefix', 'k.prefix'), expression
                    pieces.append('{component}' if expression == 'c' else '{prefix}')
            template = ''.join(pieces)
        assert template.lstrip().upper().startswith(('SELECT ', 'PRAGMA '))
        result.append(dict(line=call.lineno, template=template))
    return result


def prepare_real0087_sql(manifest, oracles):
    """Deserialize exact archived DB in memory and EXPLAIN every oracle query."""
    row = next(r for r in manifest['rows'] if r['sequence_id'] == '0087')
    archive = Path(row['archive_path'])
    archive_ref = ref(archive)
    assert archive_ref['bytes'] == row['archive_bytes'] and archive_ref['sha256'] == row['archive_sha256']
    database = next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'))
    member_name = row['storage']['archive_member_root'] + '/' + database['path']
    raw = None
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            if member.name == member_name:
                assert raw is None and member.isfile() and member.size == database['bytes']
                raw = stream.extractfile(member).read(database['bytes'] + 1)
    assert raw is not None and len(raw) == database['bytes']
    assert hashlib.sha256(raw).hexdigest() == database['sha256']
    connection = sqlite3.connect(':memory:')
    try:
        connection.deserialize(raw)
        del raw
        connection.execute('PRAGMA query_only=ON')
        assert connection.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        meta = {k: json.loads(v) for k, v in connection.execute('SELECT k,v FROM meta')}
        assert meta['schema'] == SCHEMA and meta['sequence_id'] == '0087' and meta['state']['events'] == 20
        components = [r[0] for r in connection.execute('SELECT component FROM component_catalog ORDER BY component')]
        assert components and all(type(c) is int and c >= 0 for c in components)
        inventory = {}
        for scope, oracle in oracles.items():
            assert ref(oracle['path']) == oracle
            templates = sql_templates(oracle['path'])
            prepared = 0
            for entry in templates:
                template = entry['template']
                for c in components if '{' in template else [None]:
                    query = template.format(component=c, prefix=f'pc{c}_')
                    assert 'priority_probe_witnesses' not in query and 'priority_witness_chunks' not in query
                    connection.execute('EXPLAIN ' + query, (None,) * query.count('?')).fetchall()
                    prepared += 1
            inventory[scope] = dict(source=oracle, templates=templates, statements_prepared=prepared,
                                    numerical_oracle_called=False)
        tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
    finally:
        connection.close()
    assert ref(archive) == archive_ref
    return dict(sequence_id='0087', source_task=row['source_task'], archive=archive_ref,
                selected_database_member=database, physical_schema=SCHEMA, component_count=len(components),
                sqlite_tables=tables, queries=inventory, all_original_queries_prepared=True,
                witness_decoder_required_for_five_scopes=False, real_numerical_oracles_executed=False,
                coverage='one archived database schema; runtime must check every staged sequence')


def main():
    out = HERE / 'five-scope-compatibility-preparation-20261029'
    assert not out.exists()
    scope_ref = ref(HERE / 'remaining-original-teacher-scopes-20261029.json')
    assert scope_ref['sha256'] == SCOPE_SHA
    scope = read_ref(scope_ref)
    request = scope['complete_supplement_request']
    oracles = request['oracles']
    for record in oracles.values():
        assert ref(record['path']) == record
    original = Path(oracles['structure']['path']).read_bytes()
    candidate = derive_structure(original)
    out.mkdir()
    target = out / 'teacher_structure_shared_v2.py'
    target.write_bytes(candidate)
    try:
        finite = run_finite_controls(out, oracles, target)
        sql = prepare_real0087_sql(read_ref(scope['input_manifest']), oracles)
        for record in oracles.values():
            assert ref(record['path']) == record
        assert target.read_bytes() == derive_structure(Path(oracles['structure']['path']).read_bytes())
        report = dict(kind='teacher3407_five_scope_schema_and_SQL_preparation_v1',
            at=datetime.datetime.now().astimezone().isoformat(), entry=ref(__file__), source_scope=scope_ref,
            versioned_structure=ref(target), original_oracles=oracles,
            derivation='one additional accepted schema value; every other source byte unchanged',
            original_frozen_files_modified=False, report_headers_rewritten=False,
            semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
            finite_software_controls=finite, actual_archive_SQL_preparation=sql,
            original_cache203_admission_still_required=True, real_numeric_supplement_executed=False,
            execution_authorized_by_this_record=False, full_teacher_admitted=False,
            priority_training_admitted=False, current_live_tasks_changed=False,
            remaining=['Bind and read back all original seed3407 cache, checkpoint and receipt inputs.',
                       'Qualify five-scope runtime and one complete sequence under the applicable authorization.',
                       'Check all 46 original sequence/source/database identities at runtime.',
                       'Join missing five with collected qualified trajectory and factor reports.'])
        path = out / 'compatibility-report.json'
        with path.open('x') as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        assert json.loads(path.read_bytes()) == report
        print(json.dumps(dict(report=ref(path), fixture_cases=len(finite['cases']),
            rejected_mutations=len(finite['rejected_mutations']),
            real_SQL_templates=sum(len(x['templates']) for x in sql['queries'].values()),
            real_numerical_execution=False, teacher_admitted=False)))
    except BaseException as error:
        with (out / 'preparation-failure.json').open('x') as stream:
            json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),
                error=type(error).__name__, message=str(error), real_numerical_oracles_executed=False,
                real_experiment_retried=False, outputs_preserved=True), stream, indent=2)
        raise


if __name__ == '__main__':
    main()
