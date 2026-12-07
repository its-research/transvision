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


def independent_original_factors(database, contract):
    """Original frozen1e-4 function and already accepted all-row model logits."""
    folder=Path('/factor-source')
    assert sha(folder/'runner.py')==contract['factor_wrapper_SHA']
    assert sha(folder/'frozen-factor-collector.py')==contract['factor_source_SHA']
    spec=importlib.util.spec_from_file_location('qualified_original_factor_helper',folder/'runner.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    verify,function_sha=module.frozen_factor(folder/'frozen-factor-collector.py')
    assert function_sha==contract['factor_function_source_SHA']
    root=Path('/reference')
    for name,pin in contract['factor_reference_receipts'].items():assert sha(root/name)==pin
    manifest=json.loads((root/'reference-manifest.json').read_bytes())
    assert manifest['assets']==contract['factor_reference_assets']
    terminal=json.loads((root/'terminal.json').read_bytes())
    assert terminal['status']=='completed' and terminal['verified_files']==4 and terminal['verified_bytes']==93178447
    rows=[];counts={}
    for spec in manifest['assets']:
        file=root/(spec['key']+'.jsonl')
        assert file.stat().st_size==spec['bytes'] and sha(file)==spec['sha256']
        with file.open('rb') as stream:
            for line in stream:
                record=json.loads(line);sid=record['sequence_id'];assert record['row']==counts.get(sid,0)
                counts[sid]=record['row']+1
                if sid=='0030':rows.append(record)
    assert len(counts)==46 and sum(counts.values())==229212 and len(rows)==3299
    result=verify(database,rows,contract['factor_origin_us'])
    assert result['rows']==3299 and result['atol']==result['rtol']==1e-4
    for spec in manifest['assets']:assert sha(root/(spec['key']+'.jsonl'))==spec['sha256']
    return result


def execute(contract_path, expected_sha, output):
    contract = pinned_json(contract_path, expected_sha)
    resources = runtime_contract()
    assert contract['kind'] == 'real_teacher_sequence0030_payload_cache_first_numeric_contract_v1'
    assert contract['sequence_id'] == '0030' and contract['seed'] == 1337
    assert contract['expected_events'] == 148
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    def progress(value):
        print(json.dumps(dict(value, observed_at=time.time())), flush=True)
    def write(name, value):
        with (output / name).open('x') as dst:
            json.dump(value, dst, indent=2)
    base = {'contract_sha256': expected_sha, 'sequence_id': '0030', 'seed': 1337,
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
        source_terminal = docs['source_terminal']
        storage_proof = docs['independent_storage']
        assert source['source_task']==source_terminal['source_task']==contract['task_id']
        assert source['sequence']==source_terminal['sequence']=='0030'
        assert source['complete_registered_archive_SHA']==source_terminal['registered_archive_SHA_before_and_after']==contract['archive_sha256']
        assert source['complete_registered_archive_bytes']==source_terminal['registered_archive_bytes_before_and_after']==contract['archive_bytes']
        assert source['actual_SSH_exit_code']==source['actual_whole_source_tool_exit_code']==source_terminal['actual_SSH_transfer_exit_code']==0
        assert source['all42_members_and7_dirs_verified'] and source_terminal['complete_original_archive_stream_SHA_passed']
        assert source_terminal['all42_original_file_member_SHA_passed'] and source_terminal['all7_original_directory_members_checked']
        assert source['source_receipt_SHA']==contract['metadata']['source_terminal']['sha256']
        assert source['files']==source_terminal['all7_selected_files_external_full_SHA_readback']
        source_files={Path(row['path']).name:row for row in source['files']}
        assert len(source_files)==7 and sum(row['bytes'] for row in source_files.values())==7070559331
        assert all(row['archive_member']=='rank-5/0030/'+name for name,row in source_files.items())
        assert storage_proof['all_original_witness_bytes_independently_equal'] and storage_proof['all_original_nonwitness_typed_tables_independently_equal']
        assert storage_proof['schema_and_witness_key_order_preserved']
        assert storage_proof['storage_receipt_sha256']==contract['metadata']['storage']['sha256']
        assert storage_proof['source_sha256']==report['source_sha256']==source_files['sequence-0.sqlite']['sha256']
        assert storage_proof['compact_sha256']==report['output_sha256']==sealed['decoded_sha256']
        assert storage_proof['witnesses']==report['witnesses']==21239 and storage_proof['tables']==report['tables'] and len(report['tables'])==424
        assert report['all_witness_raw_bytes_equal'] is True and report['original_database_byte_identity'] is False
        assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==6190182400
        assert report['output_bytes']==sealed['decoded_bytes']==1246150656
        assert docs['Linux_transport']['candidate_reader_SHA']==contract['reader_sources']['compact_teacher_reader.py']['sha256']
        assert docs['Linux_transport']['all_legacy_SQL_bytes_equal'] and docs['Linux_transport']['actual_container_exit_code']==0
        assert docs['Mac_transport']['all21239_witness_payloads_exact_bytes_equal'] and docs['Mac_transport']['actual_whole_tool_exit_code']==0
        plan = pinned_json('/sample/plan.json', source_files['plan.json']['sha256'])
        receipt = pinned_json('/sample/receipt.json', source_files['receipt.json']['sha256'])
        assert receipt['kind'] == 'rbf_paper_replay_receipt_v1'
        assert receipt['status'] == 'software_replay_completed' and receipt['fixture'] is False
        assert receipt['completed_events'] == plan['expected_events'] == 148
        assert receipt['completed_sequences'] == plan['expected_sequences'] == ['0030']
        assert set(receipt['databases']) == {'0030'}
        assert receipt['databases']['0030'] == {'path': 'sequence-0.sqlite', 'sha256': report['source_sha256']}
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
        events = admission.events['0030']
        assert len(events) == 148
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
            assert count == report['witnesses'] == 21239
            write('independent-storage.json', dict(base, witnesses=count, all_raw_witness_SHA_pass=True,
                  typed_tables=len(report['tables']), original_database_sha256=report['source_sha256'],
                  compact_database_sha256=sealed['decoded_sha256']))
            database = Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1] == 'main'))
            with bind_compact_sqlite(database, sealed['decoded_sha256'], pins) as transport:
                isolation = contract['trajectory_isolation']
                assert sha(Path(__file__)) == contract['runner']['sha256']
                worker_path = ordinary('/job/trajectory_worker.py')
                bridge_path = ordinary('/job/isolated_trajectory_bridge.py')
                assert sha(worker_path) == isolation['worker_sha256']
                assert sha(bridge_path) == isolation['bridge_sha256']
                bridge_spec = importlib.util.spec_from_file_location('isolated_trajectory_bridge', bridge_path)
                bridge_module = importlib.util.module_from_spec(bridge_spec)
                bridge_spec.loader.exec_module(bridge_module)
                original_trajectory = refs['trajectory'].verify_database
                assert original_trajectory.__name__ == 'verify_database'
                assert Path(original_trajectory.__code__.co_filename).resolve() == Path(refs['trajectory'].__file__).resolve()
                bridge = bridge_module.IsolatedTrajectory(refs['trajectory'], database=database,
                    database_sha=sealed['decoded_sha256'], contract_path=contract_path,
                    contract_sha=expected_sha, manifest_sha=contract['metadata']['sources']['sha256'],
                    worker_path=worker_path, worker_sha=isolation['worker_sha256'], output=output)
                with bridge.install():
                    result = driver.verify_sequence(database, sealed['decoded_sha256'], refs, admission, progress)
                assert bridge.calls == 1 and bridge.completed and bridge.child_open_count >= 1
                assert transport.open_count >= 5 and transport.open_count + bridge.child_open_count >= 6
                assert sha(worker_path) == isolation['worker_sha256'] and sha(bridge_path) == isolation['bridge_sha256']
            assert result['targets']['events'] == len(events)
            assert result['runtime_raw_cache203_context']['final_model_sha256'] == admission.binding['final_model_sha256']
            assert result['runtime_raw_cache203_context']['rows'] == admission.proof['per_sequence_rows']['0030']
            assert result['runtime_raw_cache203_context']['complete_original_sequence'] is True
            assert result['action']['capacity_undecided_counted_as_optimal'] is False
            assert 'torch' not in sys.modules
            write('sequence-numeric-result.json', dict(base, status='numeric_checks_passed_pending_final_seal',
                  unchanged_six_oracles_complete=True, original_database_sha256=report['source_sha256'],
                  compact_database_sha256=sealed['decoded_sha256'], numeric=result,
                  elapsed_seconds=time.monotonic() - started))
            factor_result=independent_original_factors(database,contract)
            write('original-factors.json',dict(sequence='0030',source_task=contract['task_id'],original_database_SHA=report['source_sha256'],factor_report=factor_result,original_ATOL_RTOL=[1e-4,1e-4]))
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
