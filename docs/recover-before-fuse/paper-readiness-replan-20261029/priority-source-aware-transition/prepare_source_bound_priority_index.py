"""Join current full46 verifier reports to existing, unchanged training groups.

Preparation creates no trainable manifest. Complete mode first invokes the
already frozen source-aware full46 joiner. It never rewrites report identities,
reexports labels, runs a numerical oracle, or starts a model/remote task.
"""
from pathlib import Path
import argparse
import ast
import datetime
import hashlib
import json
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PIN_SHA = 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa'


def ordinary(path):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents)), path
    return path


def sha(path):
    h = hashlib.sha256()
    with ordinary(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def check_ref(row):
    p = ordinary(row['path'])
    assert p.is_file() and p.stat().st_size == row['bytes']
    assert sha(p) == row['sha256'], p
    return p


def save(path, obj):
    with path.open('x') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def load_sources():
    assert sha(HERE / 'source-pins.json') == PIN_SHA
    pins = json.loads((HERE / 'source-pins.json').read_bytes())
    paths = {k: check_ref(v) for k, v in pins['inputs'].items()}
    data = json.loads(paths['manifest'].read_bytes())
    sealed = json.loads(paths['sealed_index'].read_bytes())
    readiness = json.loads(paths['consumer_readiness'].read_bytes())
    expected = pins['expected']
    assert len(data['rows']) == len({r['sequence_id'] for r in data['rows']}) == 46
    assert sealed['task'] == data['collection_task']
    assert sealed['archive_member_readback_complete'] == sealed['exact_serialization_complete'] == 46
    assert sealed['not_registered'] == []
    assert len(sealed['sequences']) == len({r['sequence'] for r in sealed['sequences']}) == 46
    assert {r['sequence'] for r in sealed['sequences']} == {r['sequence_id'] for r in data['rows']}
    for k in ('events', 'groups', 'labels'):
        assert sum(r['serialized_counts'][k] for r in data['rows']) == expected[k]
    assert {s: sum(r['source_task'] == s for r in data['rows']) for s in expected['production_source_counts']} == expected['production_source_counts']
    assert readiness['labels'] == expected['labels']
    assert readiness['factor_rows_distinct_namespace'] == expected['factor_rows']
    assert len(readiness['source_files']) == 135
    for record in readiness['source_files']:
        check_ref(record)
    scenes = sorted(r['sequence_id'] for r in data['rows'])
    ordered = sorted(scenes, key=lambda s: (hashlib.sha256(('priority-holdout-v1:' + s).encode()).hexdigest(), s))
    held = set(ordered[:max(1, len(scenes) // 5)])
    assert sorted(held) == readiness['holdout_sequences']
    assert sorted(set(scenes) - held) == readiness['fit_sequences']
    with tarfile.open(paths['legacy_bridge_archive']) as tar:
        member = tar.getmember(pins['legacy_member'])
        assert member.isfile()
        source = tar.extractfile(member).read()
    assert hashlib.sha256(source).hexdigest() == pins['legacy_member_sha256']
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'bind_sequence')
    # Reuse the exact original per-sequence binding, including all assertions.
    ns = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<frozen-bind-sequence>', 'exec'), ns)
    return pins, paths, data, sealed, readiness, ns['bind_sequence'], hashlib.sha256(ast.dump(fn, include_attributes=False).encode()).hexdigest()


def require_complete_join(proof, expected, index_sha):
    assert proof['all46_complete_reports_numerically_joined'] is True
    assert proof['all_original_per_report_gates_preserved'] is True
    assert proof['report_headers_rewritten'] is False
    assert proof['report_index_sha256'] == index_sha
    for k in ('sequences', 'events', 'factor_rows'):
        assert type(proof[k]) is int and proof[k] == expected[k], k
    assert type(proof['targets']) is int and proof['targets'] == expected['labels']
    assert proof['production_source_counts'] == expected['production_source_counts']
    assert proof['actual_verifier_source_counts'] == {'original_a100': 0, 'restored112_payload_cache': 1, 'a100_payload_cache': 45}
    assert proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert proof['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert proof['priority_training_admitted'] is False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--numeric-index', type=Path)
    ap.add_argument('--numeric-index-sha256')
    args = ap.parse_args()
    assert not sys.flags.optimize
    output = ordinary(args.output)
    assert output.is_relative_to(BASE) and not output.exists()
    pins, paths, data, sealed, readiness, binder, binder_ast = load_sources()
    index = {r['sequence']: r for r in sealed['sequences']}
    rows = []
    snapshots = {str(check_ref(r)): r['sha256'] for r in pins['inputs'].values()}
    for row in data['rows']:
        saved = index[row['sequence_id']]
        receipt = ordinary(saved['serialization_receipt'])
        digest = saved['serialization_receipt_sha256']
        assert data['collected_metadata_snapshots'][str(receipt)] == digest and sha(receipt) == digest
        serial = json.loads(receipt.read_bytes())
        groups = ordinary(receipt.parent / 'groups.jsonl')
        assert groups.is_file()
        # Preflight uses the sealed receipt digest only, never claims a new full
        # group readback. Complete mode rereads every byte after numerical join.
        group_sha = serial['export']['groups_sha256']
        item = binder(row, saved, serial, groups, group_sha)
        item.update(groups_bytes=groups.stat().st_size, serialization_receipt=str(receipt), serialization_receipt_sha256=digest)
        rows.append(item)
        snapshots[str(receipt)] = digest
    output.mkdir()
    if args.preflight_only:
        assert args.numeric_index is None and args.numeric_index_sha256 is None
        result = dict(kind='source_aware_priority_transition_preflight_v1', at=datetime.datetime.now().astimezone().isoformat(),
                      source_pins_sha256=PIN_SHA, frozen_bind_sequence_AST_sha256=binder_ast,
                      original_consumer_sources_full_SHA_verified=135, preserved_serialization_receipts_full_SHA_verified=46,
                      existing_group_file_count=len(rows), existing_group_bytes=sum(r['groups_bytes'] for r in rows),
                      groups_full_bytes_rehashed_this_run=False, rows=rows,
                      fit_sequences=readiness['fit_sequences'], holdout_sequences=readiness['holdout_sequences'],
                      expected_only=pins['expected'], full_numeric_join_executed=False, numerical_oracle_executed=False,
                      full_teacher_accepted=False, priority_training_admitted=False, training_started=False,
                      historical_failed_projection_not_retried=True, old_projection_retry_gate_retained=True,
                      direct_preserved_group_binding_prepared=True, full_transition_executed=False,
                      source_snapshots=snapshots)
        save(output / 'preflight.json', result)
        print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'source_snapshots', 'fit_sequences', 'holdout_sequences')}))
        return
    assert args.numeric_index and args.numeric_index_sha256
    numeric_index = ordinary(args.numeric_index)
    assert sha(numeric_index) == args.numeric_index_sha256
    numeric_records = json.loads(numeric_index.read_bytes())['reports']
    assert len(numeric_records) == len({r['sequence_id'] for r in numeric_records}) == 46
    assert {r['sequence_id'] for r in numeric_records} == set(index)
    join_out = output / 'source-bound-full46-numeric-join'
    subprocess.run([sys.executable, str(paths['joiner']), '--index', str(numeric_index),
                    '--index-sha256', args.numeric_index_sha256, '--output', str(join_out)], check=True)
    join_path = join_out / 'complete46-source-bound-numeric-join.json'
    proof = json.loads(join_path.read_bytes())
    require_complete_join(proof, pins['expected'], args.numeric_index_sha256)
    reports = {r['sequence_id']: r for r in numeric_records}
    for row in rows:
        rec = reports[row['sequence_id']]
        assert sha(rec['path']) == rec['sha256']
        numeric = json.loads(Path(rec['path']).read_bytes())
        assert numeric['source_task'] == row['source_task']
        assert numeric['events'] == row['events'] and numeric['numeric']['labels'] == row['labels']
        assert sha(row['groups_path']) == row['groups_sha256']
        row['numeric_report'] = rec
    assert sha(numeric_index) == args.numeric_index_sha256
    assert all(sha(p) == value for p, value in snapshots.items())
    result = dict(kind='source_aware_complete_teacher_priority_serialized_inputs_v1',
                  at=datetime.datetime.now().astimezone().isoformat(), source_pins_sha256=PIN_SHA,
                  frozen_bind_sequence_AST_sha256=binder_ast, numeric_index_sha256=args.numeric_index_sha256,
                  numeric_join_path=str(join_path), numeric_join_sha256=sha(join_path), sequences=rows,
                  expected=pins['expected'], fit_sequences=readiness['fit_sequences'], holdout_sequences=readiness['holdout_sequences'],
                  full46_numeric_and_exact_serialization_bound=True, groups_full_bytes_rehashed_this_run=True,
                  groups_reexported=False, report_headers_rewritten=False, numerical_oracle_executed=False,
                  full_teacher_scientific_acceptance=False, priority_training_admitted=False, training_started=False,
                  source_snapshots=snapshots,
                  remaining=['Full causal/raw/model/cache/main applicability admission',
                             'Matching frozen Linux runtime and explicit package/execution authorization',
                             'Original complete exporter admission manifest; this index is not a training manifest',
                             'Ten epochs, frozen train-only holdout selection, independent checkpoint and runtime audit'])
    save(output / 'complete46-preserved-groups-source-bound-index.json', result)
    print(json.dumps({'source_bound_sequences': 46, 'groups_reexported': False, 'priority_training_admitted': False}))


if __name__ == '__main__':
    main()
