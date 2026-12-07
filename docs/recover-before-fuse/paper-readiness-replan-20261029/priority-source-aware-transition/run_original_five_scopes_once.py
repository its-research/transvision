"""First local five-scope supplement; original numeric functions and tolerances.

This does not rerun target/trajectory, publish an asset, or alter a live task.
It deliberately admits only the already collected sequence 0087. A new output
directory is mandatory; an unsuccessful attempt is retained, never resumed.
"""
from pathlib import Path
import argparse
import datetime
import faulthandler
import hashlib
import importlib.util
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
import traceback

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
ORDER = ('runtime_raw_cache203_context', 'structure', 'causal', 'fresh_state', 'action')
SCHEMA = 'persistent_exclusive_completion_teacher_shared_probe_witness_v2'
PINS = {
    'scope': ('remaining-original-teacher-scopes-20261029.json',
              'b948ad5fc20604b79ccada2feb72f1db4f4558c2f58ca96c6b175e10c08327c7'),
    'schema': ('five-scope-compatibility-preparation-20261029/compatibility-report.json',
               'f7d9834d8011feedb1bd5989f095412b24d1fd41587e7a7278243d9f2ca06069'),
    'cache': ('seed3407-original-cache-context-preparation-20261029/constructor-only-binding.json',
              '0b67b70a7704324435aa8aa525a1cae6537c060cc3ed05082ca9d4865eee652b'),
}
TARGET = BASE / 'teacher3407-full0087-reference-complete-observation-20261028T0935/readback/output/independent-targets.json'
TARGET_SHA = 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
TRAJECTORY_FLAGS = (
    'all_initial_live_states_and_archived_prefix_counts_reconstructed',
    'all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed',
    'all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed',
    'all_raw_probe_root_support_and_exclusive_mass_verified',
    'all_18_features_and_signed_targets_independently_recomputed',
    'all_probe_operations_and_charged_steps_reconstructed',
)


def now():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), path
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def read_ref(record):
    assert ref(record['path']) == record, record['path']
    return json.loads(Path(record['path']).read_bytes())


def write(path, data):
    with Path(path).open('x') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    assert json.loads(Path(path).read_bytes()) == data


def prepare_contract():
    proofs = {}
    for name, (relative, digest) in PINS.items():
        record = ref(HERE / relative)
        assert record['sha256'] == digest
        proofs[name] = record
    scope, schema, cache = (read_ref(proofs[k]) for k in ('scope', 'schema', 'cache'))
    request = scope['complete_supplement_request']
    assert request['scope_order'] == list(ORDER)
    assert request['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert request['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    assert request['target_trajectory_recomputation_requested'] is False
    assert schema['original_oracles'] == request['oracles']
    manifest_ref = scope['input_manifest']
    manifest = read_ref(manifest_ref)
    row = next(r for r in manifest['rows'] if r['sequence_id'] == '0087')
    selected = next(r for r in request['sequences'] if r['sequence_id'] == '0087')
    database = next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'))
    assert database == selected['database']
    assert row['source_task'] == selected['source_task']
    assert row['archive_sha256'] == selected['archive_sha256']
    assert selected['expected_events'] == row['serialized_counts']['events'] == 20
    assert selected['expected_labels'] == row['serialized_counts']['labels'] == 17307
    sources = dict(request['oracles'], versioned_structure=schema['versioned_structure'])
    sources.update({'cache_dependency/' + k: v for k, v in cache['sources'].items()})
    tree = BASE / 'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'
    sources['independent_root_tree'] = ref(tree)
    assert sources['independent_root_tree']['sha256'] == '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
    for r in sources.values():
        assert ref(r['path']) == r
    original = Path(sources['structure']['path']).read_bytes()
    needle = b"'persistent_exclusive_completion_teacher_raw_probe_witness_v1'}"
    replacement = needle[:-1] + b",'" + SCHEMA.encode() + b"'}"
    assert original.count(needle) == 1
    assert Path(sources['versioned_structure']['path']).read_bytes() == original.replace(needle, replacement, 1)
    for r in cache['constructor_read_files']:
        assert ref(r['path']) == r
    assert cache['checkpoint']['sha256'] == request['checkpoint_sha256']
    assert ref(cache['checkpoint']['path']) == cache['checkpoint']
    target_ref = ref(TARGET)
    assert target_ref['sha256'] == TARGET_SHA
    target = read_ref(target_ref)
    validate_target(target, selected, request)
    archive_ref = ref(row['archive_path'])
    assert archive_ref['sha256'] == row['archive_sha256']
    assert archive_ref['bytes'] == row['archive_bytes']
    return dict(proofs=proofs, manifest=manifest_ref, sequence=selected, row=row,
                sources=sources, checkpoint=cache['checkpoint'], cache=cache,
                request=request, target_report=target_ref, archive=archive_ref)


def validate_target(target, selected, request):
    assert target['sequence_id'] == selected['sequence_id'] == '0087'
    assert target['events'] == selected['expected_events'] == 20
    assert target['database_sha256'] == selected['database']['sha256']
    assert target['archive_sha256'] == selected['archive_sha256']
    assert target['source_task'] == selected['source_task']
    for scope in ('numeric', 'trajectory'):
        assert target[scope]['events'] == 20 and target[scope]['labels'] == 17307
        assert target[scope]['atol'] == target[scope]['rtol'] == 1e-8
    for key in TRAJECTORY_FLAGS:
        assert target['trajectory'][key] is True
    factor = target['original_factors']
    assert factor['rows'] == 442 and factor['atol'] == factor['rtol'] == 1e-4
    assert factor['database_sha256'] == selected['database']['sha256']
    for key in ('final_model_sha256', 'checkpoint_sha256'):
        assert factor['reference_binding'][key] == request[key]
    assert target['priority_training_admitted'] is False


def validate_results(results, selected, request, target):
    assert tuple(results) == ORDER
    for name, value in results.items():
        assert value['events'] == selected['expected_events'] == 20, name
        if name != 'causal':
            assert value['database_sha256'] == selected['database']['sha256'], name
            assert value['atol'] == value['rtol'] == 1e-8, name
    raw = results['runtime_raw_cache203_context']
    assert raw['sequence_id'] == results['structure']['sequence_id'] == results['fresh_state']['sequence'] == '0087'
    assert raw['rows'] == results['causal']['observations'] == target['trajectory']['observations']
    assert raw['complete_original_sequence'] is True and raw['original_sequence_events'] == 20
    assert raw['all_203_features_and_world_state_values_bound_to_raw_cache'] is True
    assert raw['all_contexts_bound_to_exact_first_arrival_history'] is True
    for key in ('final_model_sha256', 'checkpoint_sha256', 'cache_manifest_sha256'):
        assert raw[key] == request[key]
    assert results['structure']['strict_explicit_residual_partition_pass'] is True
    assert results['structure']['declared_fixed_support_coverage_pass'] is True
    assert results['structure']['all_padded_mass_arithmetic_independently_verified'] is True
    for key in ('raw_observation_bytes_and_scalar_columns_verified',
                'all_cumulative_raw_factor_commit_digests_verified',
                'all_admitted_information_and_arrivals_before_decision', 'no_old_factor_rescore'):
        assert results['causal'][key] is True
    assert results['fresh_state']['stored_states_and_chosen_outputs_checked'] is True
    assert results['fresh_state']['states'] > 0
    for key in ('all_selected_actions_raw_support_legal', 'bounded_search_gap_and_shared_budget_verified',
                'action_domain_not_restricted_to_retained_posterior', 'own_selected_state_export_verified'):
        assert results['action'][key] is True
    validate_target(target, selected, request)


def resource_admission(out, database_bytes):
    assert platform.system() == 'Darwin', 'this first execution is local Mac only'
    assert out.is_absolute() and out.is_relative_to(BASE) and not out.exists()
    assert out.parent.is_dir() and not any(p.is_symlink() for p in (out.parent, *out.parent.parents))
    pressure = subprocess.run(['/usr/bin/memory_pressure', '-Q'], check=True, capture_output=True, text=True).stdout
    match = re.search(r'System-wide memory free percentage:\s*(\d+)%', pressure)
    assert match, pressure
    free_percent = int(match.group(1))
    disk = shutil.disk_usage(out.parent)
    # Admission guard only: no CPU/RAM/thread/affinity cap is installed.
    assert free_percent >= 20, ('insufficient current Mac memory headroom', free_percent)
    assert disk.free >= max(5 * 1024**3, database_bytes * 3), ('external free space', disk.free)
    return dict(at=now(), memory_pressure_query=pressure, available_memory_percent=free_percent,
                external_free_bytes=disk.free, cpu_count=os.cpu_count(),
                limits_applied=False, GPU_used=False, CPU_only=True,
                inherited_environment={k: os.environ.get(k) for k in
                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')})


def stage_database(contract, out):
    row, selected = contract['row'], contract['sequence']['database']
    expected = {r['path']: r for r in row['storage']['members']}
    root = row['storage']['archive_member_root'].rstrip('/')
    found = {}
    destination = out / 'original-0087.sqlite'
    with tarfile.open(contract['archive']['path'], 'r:gz') as archive:
        for member in archive:
            assert not member.issym() and not member.islnk()
            if member.isdir():
                continue
            assert member.isfile() and member.name.startswith(root + '/')
            relative = member.name[len(root) + 1:]
            assert relative in expected and relative not in found, relative
            wanted = expected[relative]
            assert member.size == wanted['bytes']
            digest = hashlib.sha256()
            stream = archive.extractfile(member)
            sink = destination.open('xb') if relative == selected['path'] else None
            try:
                for block in iter(lambda: stream.read(1024**2), b''):
                    digest.update(block)
                    if sink:
                        sink.write(block)
            finally:
                stream.close()
                if sink:
                    sink.close()
            assert digest.hexdigest() == wanted['sha256'], relative
            found[relative] = wanted
    assert found == expected
    database_ref = ref(destination)
    assert database_ref['sha256'] == selected['sha256'] and database_ref['bytes'] == selected['bytes']
    assert ref(contract['archive']['path']) == contract['archive']
    with sqlite3.connect(destination.as_uri() + '?mode=ro', uri=True) as db:
        db.execute('PRAGMA query_only=ON')
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
        meta = {k: json.loads(v) for k, v in db.execute('SELECT k,v FROM meta')}
        assert meta['schema'] == SCHEMA and meta['sequence_id'] == '0087'
        assert meta['state']['events'] == 20
    return dict(archive=contract['archive'], members=found, database=database_ref,
                original_metadata_and_all_database_bytes_unchanged=True)


def load(name, record):
    assert name not in sys.modules and ref(record['path']) == record
    spec = importlib.util.spec_from_file_location(name, record['path'])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert sys.flags.optimize == 0 and 'torch' not in sys.modules
    contract = prepare_contract()
    out = args.output.absolute()
    resource = resource_admission(out, contract['sequence']['database']['bytes'])
    out.mkdir()
    started, wall, cpu = now(), time.monotonic(), time.process_time()
    native_log = (out / 'native-failure-stacks.txt').open('x')
    faulthandler.enable(native_log)
    stage = 'source_readback'
    def progress(value):
        record = dict(at=now(), stage=stage, wall_seconds=time.monotonic()-wall,
                      CPU_seconds=time.process_time()-cpu, progress=value)
        with (out / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    try:
        write(out / 'attempt-start.json', dict(started=started, pid=os.getpid(), entry=ref(__file__),
            scope=list(ORDER), sequence_id='0087', sources=contract['sources'],
            preparation_proofs=contract['proofs'], resource_admission=resource,
            existing_target_report=contract['target_report'], numeric_tolerances=[1e-8, 1e-8],
            authorization_basis='Direct human request to complete the A-K plan and its independent teacher gates; first local missing-five execution, no previously failed scope retry.',
            publication=False, transfer=False, target_trajectory_rerun=False,
            live_task_mutations=False, automatic_retry=False))
        staged = stage_database(contract, out)
        write(out / 'source-readback.json', staged)
        sources = contract['sources']
        sys.path.insert(0, str(Path(sources['runtime_raw_cache203_context']['path']).parent))
        cache = load('original_five_scope_final_cache', sources['runtime_raw_cache203_context'])
        load('teacher_structure', sources['structure'])
        modules = {
            'structure': load('versioned_shared_schema_structure', sources['versioned_structure']),
            'causal': load('original_five_scope_causal', sources['causal']),
            'fresh_state': load('original_five_scope_fresh', sources['fresh_state']),
            'action': load('original_five_scope_action', sources['action']),
        }
        admission = cache.CacheAdmission(3407, Path(contract['checkpoint']['path']))
        assert admission.binding == contract['cache']['cache_constructor_binding']
        members = {}
        for key, record in admission.frames.items():
            if key[0] == '0087':
                for role in ('metadata', 'arrays'):
                    item = record['manifest_entry'][role]
                    relative = Path(item['path'])
                    assert not relative.is_absolute() and '..' not in relative.parts
                    item_ref = ref(admission.root / relative)
                    assert item_ref['bytes'] == item['bytes'] and item_ref['sha256'] == item['sha256']
                    members[item_ref['path']] = item_ref
        assert members
        import numpy as np
        write(out / 'cache-environment-readback.json', dict(
            binding=admission.binding, raw_sequence_members=list(members.values()),
            all_sequence_cache_member_bytes_read_back=True, raw_member_count=len(members),
            raw_member_bytes=sum(r['bytes'] for r in members.values()),
            original_cache_frame_per_read_SHA_checks_retained=True,
            python=sys.version, executable=sys.executable, platform=platform.platform(),
            numpy_version=np.__version__, numpy_config=np.__config__.show(mode='dicts'),
            original_constructor_inputs=contract['cache']['constructor_read_files']))
        database, digest = Path(staged['database']['path']), staged['database']['sha256']
        results, stages = {}, {}
        numeric_started = now()
        for stage in ORDER:
            stage_wall, stage_cpu, stage_started = time.monotonic(), time.process_time(), now()
            progress({'event': 'scope_begin'})
            if stage == 'runtime_raw_cache203_context':
                result = cache.verify_database(database, digest, admission, progress=progress)
            elif stage == 'structure':
                result = modules[stage].audit_database(database, digest, progress)
            elif stage == 'causal':
                result = modules[stage].verify_database(database, digest)
            else:
                result = modules[stage].verify_database(database, digest, progress)
            path = out / (stage + '.json')
            write(path, result)  # Preserve the exact original report; no header promotion.
            results[stage] = result
            stages[stage] = dict(started=stage_started, finished=now(),
                wall_seconds=time.monotonic()-stage_wall, CPU_seconds=time.process_time()-stage_cpu,
                report=ref(path))
            progress({'event': 'scope_end', 'report': stages[stage]})
        validate_results(results, contract['sequence'], contract['request'], read_ref(contract['target_report']))
        assert ref(database) == staged['database']
        for r in sources.values():
            assert ref(r['path']) == r
        assert ref(TARGET) == contract['target_report'] and 'torch' not in sys.modules
        write(out / 'completion.json', dict(kind='teacher3407_original_five_scope_single_sequence_execution_v1',
            started=started, numerical_started=numeric_started, finished=now(),
            wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu,
            sequence_id='0087', events=20, stages=stages, scope_order=list(ORDER),
            all_five_numeric_checks_passed=True, database=staged['database'],
            original_source_task=contract['sequence']['source_task'], input_archive=contract['archive'],
            sources=sources, entry=ref(__file__), existing_target_report=contract['target_report'],
            source_readback=ref(out/'source-readback.json'), cache_readback=ref(out/'cache-environment-readback.json'),
            attempt_start=ref(out/'attempt-start.json'), progress=ref(out/'progress.jsonl'),
            source_headers_rewritten=False, full46_teacher_admitted=False,
            priority_training_admitted=False, paper_readiness=False,
            final_collection_still_required=True, automatic_retry=False))
    except BaseException as error:
        traceback.print_exc()
        write(out / 'failure.json', dict(started=started, failed=now(), stage=stage,
            wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu,
            error=type(error).__name__, message=str(error), traceback=traceback.format_exc(),
            prior_successful_scope_reports_preserved=True, automatic_retry=False,
            full46_teacher_admitted=False, priority_training_admitted=False))
        raise
    finally:
        faulthandler.disable()
        native_log.close()


if __name__ == '__main__':
    main()
