"""112 report reader only; original source7, archive and transport joins remain required."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import platform

POSTCHECK_SHA = '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
ACCEPT_SHA = '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
ORIGINAL_DB_SHA = 'd0428d4bc4911de870d7a943c5c2c19837201c9148c91c8ec9df843a7555eaae'
COMPACT_DB_SHA = 'aa76e6c3a7abeebf3041dd28879e886fed51bdf2ca2520144fd0e6a0fd3f6334'


def sha(path):
    assert platform.system() == 'Linux', 'SHA must execute on remote Linux'
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def verify_numeric_records(n, report, storage, factor, contract_sha, original_postconditions, common):
    assert platform.system() == 'Linux', 'Report checks must execute on remote Linux'
    assert report['unchanged_six_oracles_complete'] and report['sequence_id'] == '0050' and report['seed'] == 1337
    assert report['original_database_sha256'] == ORIGINAL_DB_SHA
    assert report['compact_database_sha256'] == COMPACT_DB_SHA
    assert storage['all_raw_witness_SHA_pass'] and storage['witnesses'] == 16748 and storage['typed_tables'] == 514
    assert n['targets']['events'] == 169 and n['causal']['observations'] == 3895
    context = n['runtime_raw_cache203_context']
    assert context['complete_original_sequence'] and context['sequence_id'] == '0050' and context['seed'] == 1337
    for key, value in common.items():
        assert context[key] == value
    for key in ['structure', 'fresh_state', 'action', 'runtime_raw_cache203_context', 'targets']:
        assert n[key]['atol'] == n[key]['rtol'] == 1e-8
    postconditions = original_postconditions(n)
    assert factor['sequence'] == '0050' and factor['original_database_SHA'] == report['original_database_sha256']
    assert factor['factor_report']['rows'] == 3895 and factor['factor_report']['atol'] == factor['factor_report']['rtol'] == 1e-4
    assert report['contract_sha256'] == contract_sha
    return postconditions


def read_completed_reports(root, postcheck_path, frozen_source_root):
    assert platform.system() == 'Linux', 'This reader must execute on remote Linux'
    root = Path(root).resolve(strict=True)
    postcheck_path = Path(postcheck_path).resolve(strict=True)
    assert sha(postcheck_path) == POSTCHECK_SHA
    spec = importlib.util.spec_from_file_location('original_unchanged_teacher_report_postconditions', postcheck_path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    source_root = Path(frozen_source_root).resolve(strict=True)
    accept = source_root / 'source-freezes/rbf-capacity-undecided-teacher-full-target-admission-v2-20261002/accept.py'
    assert sha(accept) == ACCEPT_SHA
    common.B = source_root  # Only data-root relocation; pinned original function is unchanged.
    cp = root / 'first0050-complete-cache-candidate-contract.json'
    contract_sha = sha(cp)
    verification = root / 'output/verification'
    load = lambda name: json.loads((verification / name).read_bytes())
    terminal = load('terminal.json')
    report = load('sequence-numeric-result.json')
    storage = load('independent-storage.json')
    factor = load('original-factors.json')
    assert terminal['status'] == 'completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
    assert terminal['contract_sha256'] == report['contract_sha256'] == contract_sha
    assert sha(verification / 'sequence-numeric-result.json') == terminal['numeric_result_sha256']
    assert sha(verification / 'independent-storage.json') == terminal['independent_storage_sha256']
    post = verify_numeric_records(report['numeric'], report, storage, factor, contract_sha,
                                  common.original_postconditions, common.COMMON)
    assert post['source_SHA'] == ACCEPT_SHA
    return dict(sequence='0050', events=169, factor_rows=3895,
                original_numeric_report_conditions_passed=True, original_postconditions=post,
                semantic_tolerance=[1e-8, 1e-8], factor_tolerance=[1e-4, 1e-4],
                original_accept_source_SHA256=ACCEPT_SHA,
                frozen_source_root_relocated_without_function_change=True,
                numeric_oracles_reexecuted=False, original7_source_SHA_join_still_required=True,
                registered_archive_recheck_still_required=True,
                contract_manifest_and_all_outputs_transport_join_still_required=True,
                full_scoped_acceptance=False, full46_accepted=False, priority_training_admitted=False)


if __name__ == '__main__':
    assert platform.system() == 'Linux', 'This reader must execute on remote Linux'
    ap = argparse.ArgumentParser()
    ap.add_argument('--job-root', required=True, type=Path)
    ap.add_argument('--frozen-postcheck', required=True, type=Path)
    ap.add_argument('--frozen-source-root', required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(read_completed_reports(args.job_root, args.frozen_postcheck, args.frozen_source_root)))
