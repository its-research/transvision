"""Original raw teacher1337/0087, unchanged frozen six oracles, first attempt only."""

from pathlib import Path

import argparse,hashlib,importlib.util,json,os,sys,time

R=Path("/Volumes/Data/test/recover-before-fuse")

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as src:
        for block in iter(lambda: src.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()

def ordinary(path):
    path = Path(path).absolute()
    if not path.is_file() or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('ordinary non-symlink input required')
    return path

def pinned_json(path, expected):
    path = ordinary(path)
    if sha(path) != expected:
        raise ValueError('metadata SHA mismatch: ' + str(path))
    return json.loads(path.read_bytes())

def full_inputs(root, proof_root, manifest_sha, progress):
    manifest = pinned_json(proof_root / 'input-manifest.json', manifest_sha)
    receipt = json.loads(ordinary(proof_root / 'transfer-result.json').read_bytes())
    if (receipt.get('status') != 'completed' or
            receipt.get('full_input_transfer_verified') is not True or
            receipt.get('manifest_sha256') != manifest_sha or
            receipt.get('verified_files') != 32692):
        raise ValueError('full input transfer gate absent')
    entries = manifest['files']
    if (manifest['seed'] != 1337 or len(entries) != 32692 or
            len({x['name'] for x in entries}) != len(entries) or
            sum(x['bytes'] for x in entries) != manifest['total_bytes'] or
            manifest['total_bytes'] != 3289972388):
        raise ValueError('original input coverage changed')
    for i, entry in enumerate(entries):
        relative = Path(entry['name'])
        if (relative.is_absolute() or '..' in relative.parts or '\\' in entry['name'] or
                not relative.parts or relative.parts[0] not in ('artifacts', 'receipts')):
            raise ValueError('unsafe original input path')
        target = ordinary(root / relative)
        if target.stat().st_size != entry['bytes'] or sha(target) != entry['sha256']:
            raise ValueError('original input bytes differ: ' + entry['name'])
        if (i + 1) % 2000 == 0:
            progress({'stage': 'independent_original_input_readback', 'files': i + 1})
    return manifest

def runtime_contract():
    assert sys.platform == 'linux'
    import resource,shutil
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    return {'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
            'MemAvailable_observed':mem['MemAvailable'],
            'RLIMIT_AS_observed':list(resource.getrlimit(resource.RLIMIT_AS)),
            'CPU_cgroup_observed':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            'RAM_cgroup_observed':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
            'BLAS_environment_observed':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            'output_free_bytes':shutil.disk_usage('/output').free,
            'new_CPU_RAM_affinity_BLAS_or_CUDA_limits_added':False}


def validate_source_proof(proof, members):
    assert proof['sequence'] == '0087' and proof['rank'] == 3
    assert proof['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert proof['registered_archive_bytes_before_and_after'] == 50704915030
    assert proof['registered_archive_SHA_before_and_after'] == '6b85ea0369aeb9b4fab95239870da9effb69a79110388c717e96e1fccad0b8dd'
    for key in ('complete_original_archive_stream_SHA_passed',
                'all42_original_file_member_SHA_passed',
                'all7_original_directory_members_checked',
                'input_source_bytes_ready_for_later_numeric_admission'):
        assert proof[key] is True
    assert proof['actual_SSH_transfer_exit_code'] == 0
    assert proof['numeric_execution'] is False and proof['source_deleted'] is False
    rows = proof['all7_selected_files_external_full_SHA_readback']
    expected_names = {'audit.jsonl', 'plan.json', 'predictions.jsonl', 'receipt.json',
                      'resources.json', 'sequence-0.sqlite', 'timings.json'}
    assert set(members) == expected_names and len(rows) == 7
    names = set()
    for row in rows:
        name = Path(row['path']).name
        assert name in expected_names and name not in names
        names.add(name)
        assert row['archive_member'] == 'rank-3/0087/' + name
        assert (row['bytes'], row['sha256']) == (members[name]['bytes'], members[name]['sha256'])
    assert names == expected_names


def prepare(contract_path, contract_sha, progress):
    contract = pinned_json(contract_path, contract_sha)
    assert contract['kind'] == 'original_teacher1337_sequence0087_raw_six_oracles_v1'
    assert contract['sequence_id'] == '0087' and contract['seed'] == 1337
    assert contract['expected_events'] == 20 and contract['first_numeric_attempt_only'] is True
    assert contract['prior0010_failure_retried'] is False
    assert contract['runner']['sha256'] == sha('/job/run_sequence0087_original_raw_numeric.py')
    docs = {key: pinned_json(Path('/job') / pin['name'], pin['sha256'])
            for key, pin in contract['metadata'].items()}
    members = docs['members']['files']
    validate_source_proof(docs['source_ready'], members)
    assert docs['members']['archive_sha256'] == contract['archive_sha256']
    assert docs['members']['archive_bytes'] == contract['archive_bytes']
    for name, pin in docs['sources']['files'].items():
        f = ordinary(R / name)
        assert f.stat().st_size == pin['bytes'] and sha(f) == pin['sha256']
    for name, pin in members.items():
        f = ordinary(Path('/sample') / name)
        assert f.stat().st_size == pin['bytes'] and sha(f) == pin['sha256']
    full_inputs(R, Path('/inputs'), contract['input_manifest_sha256'], progress)
    plan = pinned_json('/sample/plan.json', members['plan.json']['sha256'])
    receipt = pinned_json('/sample/receipt.json', members['receipt.json']['sha256'])
    assert plan['fixture'] is receipt['fixture'] is False
    assert receipt['kind'] == 'rbf_paper_replay_receipt_v1'
    assert receipt['status'] == 'software_replay_completed'
    assert plan['expected_sequences'] == receipt['completed_sequences'] == ['0087']
    assert plan['expected_events'] == receipt['completed_events'] == 20
    assert set(receipt['databases']) == {'0087'}
    assert receipt['databases']['0087'] == {'path':'sequence-0.sqlite', 'sha256':members['sequence-0.sqlite']['sha256']}
    assert plan['configuration']['allocation'] == 'teacher' and plan['configuration']['method'] == 'rbf'
    assert plan['protocol']['dataset'] == 'spd' and plan['protocol']['split'] == 'train'
    folder = R / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location('original_raw_sequence0087_frozen_acceptor', folder / 'accept_final_refit_capacity_teacher.py')
    acceptor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acceptor)
    driver, refs = acceptor.modules()
    assert refs['cache203'].ATOL == refs['cache203'].RTOL == refs['fresh'].ATOL == refs['fresh'].RTOL == 1e-8
    checkpoint = R / 'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
    admission = refs['cache203'].CacheAdmission(1337, checkpoint)
    assert admission.binding == docs['constructor']['binding']
    assert plan['model_binding']['checkpoint_sha256'] == admission.binding['checkpoint_sha256']
    assert plan['model_binding']['model_sha256'] == admission.binding['final_model_sha256']
    assert plan['model_binding']['seed'] == 1337
    assert plan['cache_sha256'] == admission.binding['cache_manifest_sha256']
    events = admission.events['0087']
    assert len(events) == 20
    assert hashlib.sha256(json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == plan['events_sha256']
    import sqlite3
    assert sqlite3.connect.__module__ == '_sqlite3', 'original SQLite binding required'
    assert 'compact_teacher_oracle_adapter' not in sys.modules
    assert 'compact_teacher_reader' not in sys.modules and 'torch' not in sys.modules
    return contract, docs, driver, refs, admission, events, checkpoint


def execute(contract_path, expected_sha, output):
    resources = runtime_contract()
    assert resources['MemAvailable_observed'] > 8 * 1024**3
    assert resources['output_free_bytes'] > 8 * 1024**3
    output.mkdir(exist_ok=False)
    started = time.monotonic()

    def progress(value):
        print(json.dumps(dict(value, observed_at=time.time())), flush=True)

    def write(name, value):
        with (output / name).open('x') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write('\n')

    base = {'sequence_id':'0087', 'seed':1337, 'contract_sha256':expected_sha,
            'source_task':'da292c8e4a084b689f8b1daedbc42cbd', 'resources':resources,
            'original_raw_SQLite_no_compact_adapter':True,
            'full46_accepted':False, 'full_teacher_target_acceptance':False,
            'factor_reference_export_and_parity_accepted':False,
            'teacher3407_modified':False, 'automatic_retry':False}
    write('binding.json', base)
    try:
        contract, docs, driver, refs, admission, events, checkpoint = prepare(contract_path, expected_sha, progress)
        database = ordinary('/sample/sequence-0.sqlite')
        dbsha = docs['members']['files']['sequence-0.sqlite']['sha256']
        # This is the exact frozen driver and its original six-oracle call order.
        result = driver.verify_sequence(database, dbsha, refs, admission, progress)
        assert result['targets']['events'] == 20
        assert result['runtime_raw_cache203_context']['complete_original_sequence'] is True
        assert result['runtime_raw_cache203_context']['final_model_sha256'] == admission.binding['final_model_sha256']
        assert result['runtime_raw_cache203_context']['rows'] == admission.proof['per_sequence_rows']['0087']
        assert result['action']['capacity_undecided_counted_as_optimal'] is False
        assert 'torch' not in sys.modules and 'compact_teacher_oracle_adapter' not in sys.modules
        write('sequence-numeric-result.json', dict(base, original_database_sha256=dbsha,
              unchanged_six_oracles_complete=True, numeric=result,
              elapsed_seconds=time.monotonic()-started))
        for name, pin in docs['sources']['files'].items():
            assert sha(ordinary(R / name)) == pin['sha256']
        for name, pin in docs['members']['files'].items():
            assert sha(ordinary(Path('/sample') / name)) == pin['sha256']
        assert sha(contract_path) == expected_sha
        assert sha(checkpoint) == admission.binding['checkpoint_sha256']
        write('terminal.json', dict(base, status='completed', sequence_numeric_passed=True,
              numeric_result_sha256=sha(output / 'sequence-numeric-result.json'),
              original_database_sha256=dbsha, elapsed_seconds=time.monotonic()-started))
        progress({'phase':'sequence0087_original_six_oracles_complete', 'full46_accepted':False})
    except BaseException as error:
        write('failure.json', dict(base, error_type=type(error).__name__,
              error=str(error), elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', type=Path, required=True)
    ap.add_argument('--contract-sha256', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    execute(args.contract, args.contract_sha256, args.output)
