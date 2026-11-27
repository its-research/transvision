"""Linux-only report checks for the unchanged original 0008 runner.

Preparation only: this module has not been qualified on real A100 outputs.
It does not replace ClearML identity, complete artifact readback, source-seven
verification, or the final cohort join. It never asserts an SSH/container exit
code on behalf of a ClearML task and never executes a numerical oracle.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

CONTRACT_SHA = '1a02c2b942c6b722b0376fb2b0d1552691ae94c85434f655d4d4b80179fe8c46'
MANIFEST_SHA = '3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'
POSTCHECK_SHA = '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
RAW_SHA = 'd73cec89ad4ac6998cc3fd105394501d7b11be6c4ed3d1816293be1da35201c2'
COMPACT_SHA = 'f83341357f5f03949047b19ec4b2b3f8dd6ed21f19e89e4f17cfd941e84bd990'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordinary(path):
    path = Path(path).absolute()
    require(path.is_file(), 'missing regular file: ' + str(path))
    require(not any(p.is_symlink() for p in (path, *path.parents)), 'symlink source')
    return path


def sha(path):
    path = ordinary(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
             before.st_ctime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
             after.st_ctime_ns), 'source changed while hashing')
    return digest.hexdigest()


def read_json(path, expected=None):
    path = ordinary(path)
    before = sha(path)
    if expected is not None:
        require(before == expected, 'SHA mismatch: ' + str(path))
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == before, 'JSON changed after hash')
    return json.loads(raw)


def verify_reports(job_root, verification_root, manifest_path, postcheck_path):
    require(sys.platform == 'linux', 'execute only on admitted Linux host')
    root, v = Path(job_root), Path(verification_root)
    cp = root / 'first0008-complete-cache-candidate-contract.json'
    c = read_json(cp, CONTRACT_SHA)
    manifest = read_json(manifest_path, MANIFEST_SHA)
    require(manifest['sequence'] == '0008' and manifest['seed'] == 1337,
            'wrong manifest sequence')
    require(len(manifest['files']) == 19, 'stage coverage differs')
    names = set()
    checked = {}
    for entry in manifest['files']:
        rel = Path(entry['name'])
        require(not rel.is_absolute() and '..' not in rel.parts and
                '\\' not in entry['name'] and bool(rel.parts), 'unsafe stage path')
        require(entry['name'] not in names, 'duplicate stage path')
        names.add(entry['name'])
        item = ordinary(root / rel)
        require(item.stat().st_size == entry['bytes'], 'stage size differs')
        digest = sha(item)
        require(digest == entry['sha256'], 'stage SHA differs')
        checked[entry['name']] = digest
    terminal = read_json(v / 'terminal.json')
    require(terminal['status'] == 'completed' and
            terminal['sequence_numeric_passed'] is True and
            terminal['verified_scratch_released'] is True, 'incomplete terminal')
    report = read_json(v / 'sequence-numeric-result.json', terminal['numeric_result_sha256'])
    storage = read_json(v / 'independent-storage.json', terminal['independent_storage_sha256'])
    factor = read_json(v / 'original-factors.json')
    require(terminal['contract_sha256'] == report['contract_sha256'] == CONTRACT_SHA,
            'contract binding differs')
    require(report['unchanged_six_oracles_complete'] is True and
            report['sequence_id'] == '0008' and report['seed'] == 1337, 'wrong numeric report')
    require(report['original_database_sha256'] == RAW_SHA and
            report['compact_database_sha256'] == COMPACT_SHA, 'database identity differs')
    require(storage['all_raw_witness_SHA_pass'] is True and
            storage['witnesses'] == 18915 and storage['typed_tables'] == 574,
            'storage coverage differs')
    require(sha(postcheck_path) == POSTCHECK_SHA, 'original postchecker changed')
    spec = importlib.util.spec_from_file_location('original_unchanged_teacher_report_postconditions', postcheck_path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    n = report['numeric']
    require(n['targets']['events'] == 196 and n['causal']['observations'] == 10579,
            'event or observation coverage differs')
    context = n['runtime_raw_cache203_context']
    require(context['complete_original_sequence'] is True and
            context['sequence_id'] == '0008' and context['seed'] == 1337, 'context differs')
    for key, value in common.COMMON.items():
        require(context[key] == value, 'original context mismatch: ' + key)
    for key in ['structure', 'fresh_state', 'action', 'runtime_raw_cache203_context', 'targets']:
        require(n[key]['atol'] == n[key]['rtol'] == 1e-8, 'semantic tolerance differs')
    postconditions = common.original_postconditions(n)
    require(factor['sequence'] == '0008' and factor['original_database_SHA'] == RAW_SHA,
            'factor identity differs')
    require(factor['factor_report']['rows'] == 10579 and
            factor['factor_report']['atol'] == factor['factor_report']['rtol'] == 1e-4,
            'factor coverage or tolerance differs')
    require(c['sequence_id'] == '0008' and c['seed'] == 1337 and
            c['expected_events'] == 196, 'contract scope differs')
    require(sha(postcheck_path) == POSTCHECK_SHA, 'postchecker changed during import')
    for name, digest in checked.items():
        require(sha(root / name) == digest, 'stage changed during report checks')
    return {
        'sequence': '0008', 'seed': 1337, 'events': 196, 'factor_rows': 10579,
        'labels': n['targets']['labels'], 'postconditions': postconditions,
        'original_six_numeric_reports_passed': True,
        'original_factor_report': factor['factor_report'],
        'contract_SHA256': CONTRACT_SHA, 'stage_manifest_SHA256': MANIFEST_SHA,
        'task_identity_verified_by_this_module': False,
        'original_seven_current_SHA_verified_by_this_module': False,
        'registered_artifacts_complete_readback_by_this_module': False,
        'final_sequence_acceptance': False, 'full46_accepted': False,
        'numerical_oracle_executed': False, 'Mac_computation': False,
    }
