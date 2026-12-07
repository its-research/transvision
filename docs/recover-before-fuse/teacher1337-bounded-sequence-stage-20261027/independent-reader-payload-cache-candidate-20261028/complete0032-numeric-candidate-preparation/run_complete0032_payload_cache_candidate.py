"""Complete real sequence numerical check, never a full teacher cohort receipt.

Run inside the qualified, network-disabled CPU container, with original source
and input namespaces mounted read-only. Physical compact identity and original
archive identity remain distinct. No producer decoder or target code is loaded.
"""
import argparse
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

R = Path('/Volumes/Data/test/recover-before-fuse')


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


def compare_original_numeric_report(actual, baseline):
    """Compare every scientific field; exclude only the three known elapsed clocks."""
    import math
    skipped={('structure','elapsed_seconds'),('action','elapsed_seconds'),('targets','elapsed_seconds')}
    checked=0;maximum=0.0
    def visit(a,b,path=()):
        nonlocal checked,maximum
        if path in skipped:
            assert isinstance(a,(int,float)) and isinstance(b,(int,float))
            return
        assert type(a) is type(b),('type differs',path)
        if isinstance(a,dict):
            assert set(a)==set(b),('fields differ',path)
            for key in sorted(a):visit(a[key],b[key],path+(key,))
        elif isinstance(a,list):
            assert len(a)==len(b),('length differs',path)
            for i,(x,y) in enumerate(zip(a,b,strict=True)):visit(x,y,path+(i,))
        elif isinstance(a,float):
            assert math.isfinite(a) and math.isfinite(b)
            assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8),('numeric differs',path,a,b)
            maximum=max(maximum,abs(a-b));checked+=1
        else:
            assert a==b,('value differs',path,a,b);checked+=1
    visit(actual,baseline)
    return dict(all_non_timing_fields_consistent=True,checked_scalar_fields=checked,
                excluded_clock_fields=['structure/elapsed_seconds','action/elapsed_seconds','targets/elapsed_seconds'],
                max_summary_float_abs_difference=maximum,comparison_ATOL_RTOL=[1e-8,1e-8],
                complete_frozen_six_oracles_executed=True,formal_resource_comparison=False)


def execute(contract_path, expected_sha, output):
    contract = pinned_json(contract_path, expected_sha)
    resources = runtime_contract()
    assert contract['kind'] == 'real_teacher_sequence0032_payload_cache_candidate_numeric_contract_v1'
    assert contract['sequence_id'] == '0032' and contract['seed'] == 1337
    assert contract['expected_events'] == 138
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    def progress(value):
        print(json.dumps(dict(value, observed_at=time.time())), flush=True)
    def write(name, value):
        with (output / name).open('x') as dst:
            json.dump(value, dst, indent=2)
    base = {'contract_sha256': expected_sha, 'sequence_id': '0032', 'seed': 1337,
            'task_id': contract['task_id'], 'resources': resources,
            'full_teacher_target_acceptance': False, 'full_cohort_provenance_accepted': False,
            'paper_performance_complete': False, 'scientific_acceptance': False}
    write('binding.json', base)
    try:
        docs = {name: pinned_json(Path('/job') / spec['name'], spec['sha256'])
                for name, spec in contract['metadata'].items()}
        source_manifest = docs['sources']
        for name, spec in source_manifest['files'].items():
            target = ordinary(R / name)
            assert target.stat().st_size == spec['bytes'] and sha(target) == spec['sha256']
        for name, spec in contract['reader_sources'].items():
            target = ordinary(Path('/runtime') / name)
            assert target.stat().st_size == spec['bytes'] and sha(target) == spec['sha256']
        sys.path.insert(0, '/runtime')
        from compact_teacher_reader import decode, open_compressed
        from compact_teacher_oracle_adapter import bind_compact_sqlite
        from verify_compact_teacher_collection import table_digest
        full_inputs(R, Path('/inputs'), contract['input_manifest_sha256'], progress)
        source = docs['source_bytes']
        report = docs['storage']
        sealed = docs['sealed']
        assert source['stage'] == 'source_verified'
        assert source['archive_sha256'] == contract['archive_sha256']
        assert source['archive_bytes'] == contract['archive_bytes']
        assert report['all_witness_raw_bytes_equal'] is True
        original_binding=docs['current_source_binding']
        storage_proof=docs['independent_storage']
        assert original_binding['task_id']==contract['task_id'] and original_binding['sequence']=='0032'
        assert original_binding['original_archive_sha256']==contract['archive_sha256']
        assert original_binding['all_seven_staged_members_independently_reread'] is True
        assert storage_proof['status']=='completed' and storage_proof['all_witnesses_independently_decoded'] is True
        assert storage_proof['archive_sha256']==contract['archive_sha256']
        original_proof_row=next(r for r in storage_proof['databases'] if r['member']=='rank-6/0032/sequence-0.sqlite')
        assert original_proof_row['storage_receipt_sha256']==contract['metadata']['storage']['sha256']
        assert original_proof_row['witnesses']==21861 and original_proof_row['tables']==559
        assert report['original_database_byte_identity'] is False
        assert (report['source_bytes'], report['source_sha256']) == (
            source['files']['sequence-0.sqlite']['bytes'], source['files']['sequence-0.sqlite']['sha256'])
        assert (report['output_bytes'], report['output_sha256']) == (sealed['decoded_bytes'], sealed['decoded_sha256'])
        plan = pinned_json('/sample/plan.json', source['files']['plan.json']['sha256'])
        receipt = pinned_json('/sample/receipt.json', source['files']['receipt.json']['sha256'])
        assert receipt['kind'] == 'rbf_paper_replay_receipt_v1'
        assert receipt['status'] == 'software_replay_completed' and receipt['fixture'] is False
        assert receipt['completed_events'] == plan['expected_events'] == 138
        assert receipt['completed_sequences'] == plan['expected_sequences'] == ['0032']
        assert set(receipt['databases']) == {'0032'}
        assert receipt['databases']['0032'] == {'path': 'sequence-0.sqlite', 'sha256': report['source_sha256']}
        assert plan['fixture'] is False
        assert plan['configuration']['allocation'] == 'teacher' and plan['configuration']['method'] == 'rbf'
        assert plan['protocol']['dataset'] == 'spd' and plan['protocol']['split'] == 'train'
        folder = R / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
        sys.path.insert(0, str(folder))
        spec = importlib.util.spec_from_file_location('frozen_complete_sequence_acceptor', folder / 'accept_final_refit_capacity_teacher.py')
        acceptor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(acceptor)
        driver, refs = acceptor.modules()
        assert refs['fresh'].ATOL == refs['fresh'].RTOL == refs['cache203'].ATOL == refs['cache203'].RTOL == 1e-8
        checkpoint = R / 'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
        admission = refs['cache203'].CacheAdmission(1337, checkpoint)
        assert admission.binding == docs['constructor']['binding']
        assert plan['model_binding']['checkpoint_sha256'] == admission.binding['checkpoint_sha256']
        assert plan['model_binding']['model_sha256'] == admission.binding['final_model_sha256']
        assert plan['model_binding']['seed'] == 1337
        assert plan['cache_sha256'] == admission.binding['cache_manifest_sha256']
        events = admission.events['0032']
        assert len(events) == 138
        canonical = json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest() == plan['events_sha256']
        modules = [refs[k] for k in ('cache203', 'fresh', 'action', 'trajectory')]
        modules += [sys.modules[k] for k in ('teacher_structure', 'teacher_causal')]
        pins = [(m, source_manifest['files'][str(Path(m.__file__).relative_to(R))]['sha256']) for m in modules]
        assert 'torch' not in sys.modules
        with open_compressed('/sample/sequence-0.compact.sqlite.gz',
                stored_sha256=sealed['stored_sha256'], decoded_sha256=sealed['decoded_sha256'],
                decoded_bytes=sealed['decoded_bytes'], scratch_parent=output,
                max_scratch_bytes=2 * 1024**3, min_free_bytes=8 * 1024**3) as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            tables = {r[0] for r in db.execute("SELECT name FROM main.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
            assert tables - {'priority_probe_witnesses', 'priority_witness_chunks'} == set(report['tables'])
            for table, expected in report['tables'].items():
                assert table_digest(db, table) == expected, 'typed table differs: ' + table
            count = 0
            for key, size in db.execute('SELECT sha,raw_bytes FROM main.priority_probe_witnesses'):
                raw = decode(db, key)
                assert len(raw) == size and hashlib.sha256(raw).hexdigest() == key
                count += 1
                if count % 500 == 0:
                    progress({'stage': 'independent_witness_readback', 'rows': count})
            assert count == report['witnesses'] == source['witness_count'] == 21861
            write('independent-storage.json', dict(base, witnesses=count, all_raw_witness_SHA_pass=True,
                  typed_tables=len(report['tables']), original_database_sha256=report['source_sha256'],
                  compact_database_sha256=sealed['decoded_sha256']))
            database = Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1] == 'main'))
            with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                assert transport.open_count >= 6
            assert result['targets']['events'] == len(events)
            assert result['runtime_raw_cache203_context']['final_model_sha256'] == admission.binding['final_model_sha256']
            assert result['runtime_raw_cache203_context']['rows'] == admission.proof['per_sequence_rows']['0032']
            assert result['runtime_raw_cache203_context']['complete_original_sequence'] is True
            assert result['action']['capacity_undecided_counted_as_optimal'] is False
            assert 'torch' not in sys.modules
            baseline = pinned_json(Path('/baseline/sequence-numeric-result.json'), contract['baseline_report_SHA'])
            assert baseline['unchanged_six_oracles_complete'] and baseline['sequence_id']=='0032'
            assert baseline['original_database_sha256']==report['source_sha256']
            assert baseline['compact_database_sha256']==sealed['decoded_sha256']
            comparison = compare_original_numeric_report(result, baseline['numeric'])
            write('original-baseline-scientific-comparison.json', comparison)
            write('sequence-numeric-result.json', dict(base, status='numeric_checks_passed_pending_final_seal',
                  unchanged_six_oracles_complete=True, original_database_sha256=report['source_sha256'],
                  compact_database_sha256=sealed['decoded_sha256'], numeric=result,
                  elapsed_seconds=time.monotonic() - started))
        for name, spec in source_manifest['files'].items():
            assert sha(ordinary(R / name)) == spec['sha256'], 'frozen source changed'
        for name, spec in contract['reader_sources'].items():
            assert sha(ordinary(Path('/runtime') / name)) == spec['sha256'], 'reader source changed'
        assert sha(contract_path) == expected_sha
        assert sha(checkpoint) == admission.binding['checkpoint_sha256']
        assert sha('/sample/sequence-0.compact.sqlite.gz') == sealed['stored_sha256']
        write('terminal.json', dict(base, status='completed', sequence_numeric_passed=True,
              numeric_result_sha256=sha(output / 'sequence-numeric-result.json'),
              independent_storage_sha256=sha(output / 'independent-storage.json'),
              verified_scratch_released=True, elapsed_seconds=time.monotonic() - started))
        progress({'stage': 'sequence_numeric_complete', 'full_teacher_target_acceptance': False})
    except BaseException as e:
        write('failure.json', dict(base, status='failed', error_type=type(e).__name__, error=str(e),
                                  elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--contract', type=Path, required=True)
    p.add_argument('--contract-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    execute(args.contract, args.contract_sha256, args.output)
