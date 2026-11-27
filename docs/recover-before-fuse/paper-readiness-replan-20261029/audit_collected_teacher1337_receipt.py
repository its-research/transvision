"""Audit completed collection metadata; never execute oracles or launch tasks.

The original collector remains mandatory. This audit checks its complete receipt
against the frozen sequence inventory and rereads every collected small file.
It does not reread original multi-GB inputs, refresh platform state, or qualify
the whole cohort. Source readback claims retain the collector's original time.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

BASE = Path('/Volumes/Data/test/recover-before-fuse')
ROOT = Path(__file__).resolve().parents[3]
INDEX = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/original1337-ten-targets-ten-factors-current-source-join-20261028.json'
INDEX_SHA = '34464ca10fed71e3b1042553511d978261aa8efc87491c6ffd96a27036936f59'
POST = INDEX.parent / 'postcheck_original_rank6_completed.py'
POST_SHA = '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def safe(path, root=BASE):
    path = Path(path).absolute()
    assert path.is_relative_to(root)
    assert not any(p.is_symlink() for p in (path, *path.parents))
    return path


def load(path):
    return json.loads(Path(path).read_bytes())


def original_module():
    assert sha(POST) == POST_SHA
    spec = importlib.util.spec_from_file_location('frozen_teacher_postconditions', POST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def semantic_gates(proof, contract, report, factor, storage, terminal, row, common):
    """Pure report gates, separately testable with rejected tampered metadata."""
    sid = row['sequence']
    assert proof['sequence'] == contract['sequence_id'] == report['sequence_id'] == sid
    assert proof['seed'] == contract['seed'] == report['seed'] == 1337
    assert contract['task_id'] == report['task_id'] == factor['source_task'] == TASK
    assert proof['actual_container_exit_code'] == proof['actual_SSH_exit_code'] == 0
    for key in ('all_small_outputs_and_source_SHA_read_back',
                'source_gzip_full_SHA_reread_on112',
                'registered_original_archive_size_SHA_refreshed',
                'all7_original_source_members_current_SHA_reread',
                'original_six_numeric_oracles_passed', 'source_preserved'):
        assert proof[key] is True, key
    assert proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert proof['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert terminal['status'] == 'completed'
    assert terminal['sequence_numeric_passed'] is True
    assert terminal['verified_scratch_released'] is True
    assert report['unchanged_six_oracles_complete'] is True
    assert storage['all_raw_witness_SHA_pass'] is True
    original = row['original_database_SHA']
    assert report['original_database_sha256'] == storage['original_database_sha256'] == factor['original_database_SHA'] == original
    assert report['compact_database_sha256'] == storage['compact_database_sha256']
    n = report['numeric']
    assert n['database_sha256'] == report['compact_database_sha256']
    assert proof['events'] == contract['expected_events'] == n['targets']['events'] == row['events']
    rows = row['original_final_model_forward_rows']
    assert proof['factor_rows'] == proof['observations'] == n['causal']['observations'] == rows
    assert proof['teacher_model_improvement_labels'] == n['targets']['labels']
    context = n['runtime_raw_cache203_context']
    assert context['complete_original_sequence'] is True
    assert context['sequence_id'] == sid and context['seed'] == 1337
    for key, value in common.COMMON.items():
        assert context[key] == value, key
    for key in ('structure', 'fresh_state', 'action', 'runtime_raw_cache203_context', 'targets'):
        assert n[key]['atol'] == n[key]['rtol'] == 1e-8
    assert n['action']['capacity_undecided_counted_as_optimal'] is False
    assert factor['sequence'] == sid
    fr = factor['factor_report']
    assert fr == proof['original_factor_report']
    assert fr['rows'] == rows and fr['atol'] == fr['rtol'] == 1e-4
    # Reuse original assertions; do not add an absolute-error-only gate or a
    # cross-Python AST representation equality gate.
    original = common.original_postconditions(n)
    assert original['source_SHA'] == proof['postconditions']['source_SHA']
    return original


def audit(proof_path):
    assert not sys.flags.optimize
    proof_path = safe(proof_path)
    proof = load(proof_path)
    sid = proof['sequence']
    assert len(sid) == 4 and sid.isdigit()
    assert sha(INDEX) == INDEX_SHA
    index = load(INDEX)
    matches = [r for r in index['rows'] if r['sequence'] == sid]
    assert len(matches) == 1
    row = matches[0]
    folder = proof_path.parent
    root = safe(folder / 'readback')
    pins_path = safe(folder / 'all-small-files-SHA-readback.json')
    pins = load(pins_path)
    for name, pin in pins.items():
        rel = Path(name)
        assert not rel.is_absolute() and '..' not in rel.parts
        f = safe(root / rel, root)
        assert f.stat().st_size == pin['bytes'] and sha(f) == pin['sha256'], name
    cp = root / f'first{sid}-complete-cache-candidate-contract.json'
    assert cp.relative_to(root).as_posix() in pins
    contract = load(cp)
    report_path = safe(proof['target_report'], root)
    assert report_path == root / 'output/verification/sequence-numeric-result.json'
    v = report_path.parent
    required = [report_path, cp, v/'terminal.json', v/'original-factors.json', v/'independent-storage.json']
    for f in required:
        assert f.relative_to(root).as_posix() in pins
    report = load(report_path)
    terminal = load(v/'terminal.json')
    storage = load(v/'independent-storage.json')
    factor = load(v/'original-factors.json')
    assert sha(cp) == proof['contract_SHA'] == report['contract_sha256'] == terminal['contract_sha256'] == storage['contract_sha256']
    assert sha(report_path) == proof['target_report_SHA'] == terminal['numeric_result_sha256']
    assert sha(v/'independent-storage.json') == terminal['independent_storage_sha256']
    post = semantic_gates(proof, contract, report, factor, storage, terminal, row, original_module())
    return dict(at=datetime.datetime.now().astimezone().isoformat(), sequence=sid,
                collection_receipt=ref(proof_path), collection_source_check_time=proof['at'],
                frozen_sequence_inventory=ref(INDEX), small_files_reread=len(pins),
                original_postconditions=post, collection_metadata_audit_passed=True,
                events=row['events'], factor_rows=row['original_final_model_forward_rows'],
                source_and_platform_checks_not_refreshed_by_this_audit=True,
                numeric_oracles_reexecuted=False, index_modified=False,
                full46_accepted=False, priority_training_admitted=False,
                full_A_K_complete=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--receipt', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    result = audit(args.receipt)
    output = safe(args.output)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
