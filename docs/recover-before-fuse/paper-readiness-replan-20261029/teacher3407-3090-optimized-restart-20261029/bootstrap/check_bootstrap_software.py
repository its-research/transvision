"""Local offline controls: scheduling, source binding, archive safety, report schema.
Never calls main(), ClearML, network, any original sequence or model.
"""
from pathlib import Path
import concurrent.futures
import hashlib
import importlib.util
import io
import json
import sys
import tarfile
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
ENTRY = HERE.parent / 'entry'
REPO = HERE.parents[4]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def rejected(fn):
    try:
        fn()
    except (AssertionError, ValueError, KeyError):
        return
    raise AssertionError('Invalid control accepted')


def main():
    bootstrap = load('prepared_bootstrap_controls', HERE / 'teacher3090_optimized_bootstrap.py')
    manifest = json.loads((ENTRY / 'candidate-input-manifest.json').read_bytes())
    selected = [r for r in manifest['rows'] if r['sequence_id'] != '0087']
    assert len(selected) == 45 and len({r['sequence_id'] for r in selected}) == 45
    cases = []
    host = {i: 'GPU-synthetic-' + str(i) for i in range(8)}
    front = {host[i] for i in range(4)}; back = {host[i] for i in range(4, 8)}
    # Host inventory index and actual DeviceMinor deliberately disagree.
    observed_four = {i + 20: host[i] for i in range(4, 8)}
    index_auth = dict(physical_identity_basis='whole_host_inventory_index_uuid', expected_host_index_uuid=host)
    minor_auth = dict(physical_identity_basis='device_minor', expected_host_uuid_by_minor=host)
    result = bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu4,5,6,7', back, set(), observed_four, False)
    assert not result['inventory_index_assumed_equal_to_device_minor']
    assert result['observed_proc_device_minor_uuid'] == observed_four
    bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu0,1,2,3', front, set(), {i + 20: host[i] for i in range(8)}, False)
    bootstrap.physical_identity(minor_auth, '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7', set(host.values()), set(), host, True)
    cases.append('separate_index_and_minor_namespaces_both_allowed_proc_scopes')
    rejected(lambda: bootstrap.physical_identity(minor_auth, 'ubuntu26-2:gpu4,5,6,7', back, set(), observed_four, False))
    rejected(lambda: bootstrap.physical_identity(index_auth, '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7', set(host.values()), set(), host, True))
    rejected(lambda: bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu4,5,6,7', front, set(), observed_four, False))
    rejected(lambda: bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu4,5,6,7', back, set(), {24:host[4]}, False))
    rejected(lambda: bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu4,5,6,7', back, set(), dict(observed_four, **{'99':'foreign-GPU'}), False))
    rejected(lambda: bootstrap.physical_identity(index_auth, 'ubuntu26-2:gpu4,5,6,7', back, {host[4]}, observed_four, False))
    rejected(lambda: bootstrap.physical_identity(minor_auth, '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7', set(host.values()), set(), {i+20:v for i,v in host.items()}, True))
    cases.append('wrong_basis_wrong_group_missing_foreign_active_and_minor_mismatch_rejected')
    lock = threading.Lock(); active = 0; maximum = 0
    barrier = threading.Barrier(8)
    def operation(row):
        nonlocal active, maximum
        with lock:
            active += 1; maximum = max(maximum, active)
        if int(row['sequence_id']) < 8:
            barrier.wait(timeout=5)
        time.sleep(0.002)
        with lock:
            active -= 1
        return row['sequence_id']
    rows = [dict(sequence_id=str(i)) for i in range(45)]
    result = bootstrap.run_dynamic(rows, 8, operation)
    assert not result['failures'] and not result['unlaunched']
    assert set(result['results']) == {r['sequence_id'] for r in rows} and len(result['results']) == 45
    assert maximum == 8 and active == 0; cases.append('45_complete_sequences_once_maximum_eight')
    launched = []; failure_barrier = threading.Barrier(8)
    def failure_case(row):
        launched.append(row['sequence_id']); failure_barrier.wait(timeout=5)
        if row['sequence_id'] == '0':
            raise ValueError('controlled first-sequence failure')
        time.sleep(0.1)
        return row['sequence_id']
    failure = bootstrap.run_dynamic(rows, 8, failure_case)
    assert len(launched) == 8 and len(failure['failures']) == 1 and len(failure['results']) == 7
    assert len(failure['unlaunched']) == 37 and not failure['in_flight_terminated']
    cases.append('new_failure_stops_dispatch_inflight_preserved')
    rejected(lambda: bootstrap.run_dynamic([dict(sequence_id='a'), dict(sequence_id='a')], 8, lambda x: x))
    cases.append('duplicate_sequences_rejected')
    with tempfile.TemporaryDirectory(prefix='bootstrap-controls-', dir=HERE) as name:
        work = Path(name)
        for key, member_name, symlink, raw, duplicate in [
                ('traversal', '../escape.py', False, b'x', False),
                ('symlink', 'x.py', True, b'x', False),
                ('duplicate', 'x.py', False, b'x', True),
                ('tamper', 'x.py', False, b'y', False)]:
            archive = work / (key + '.tar'); dest = work / key; dest.mkdir()
            with tarfile.open(archive, 'w') as tar:
                m = tarfile.TarInfo(member_name); m.size = len(raw)
                if symlink:
                    m.type = tarfile.SYMTYPE; m.linkname = '/etc/passwd'; m.size = 0
                tar.addfile(m, None if symlink else io.BytesIO(raw))
                if duplicate:
                    tar.addfile(m, io.BytesIO(raw))
            rejected(lambda: bootstrap.extract_flat(archive, dest, {'x.py': dict(bytes=1, sha256=hashlib.sha256(b'x').hexdigest())}))
            cases.append(key + '_archive_rejected')
        good = work / 'good'; good.mkdir()
        names = bootstrap.extract_flat(HERE / 'optimized-source-overlay.tar', good, bootstrap.PINS['overlay_files'])
        assert names == set(bootstrap.PINS['overlay_files']); cases.append('complete_overlay_full_member_SHA')
        # Actual production read_manifest validates all 46 rows and the new binding chain.
        sys.path.insert(0, str(ENTRY))
        driver = load('offline_actual_new_driver', ENTRY / 'run_mixed_teacher_numeric.py')
        actual = driver.read_manifest(ENTRY / 'candidate-input-manifest.json', bootstrap.PINS['manifest_sha256'])
        assert len(actual['rows']) == 46; cases.append('actual_driver_46row_source_chain')
        tampered = work / 'wrong-manifest.json'; changed = dict(actual, complete_transport_and_serialization_coverage=False)
        tampered.write_text(json.dumps(changed))
        rejected(lambda: driver.read_manifest(tampered, sha(tampered))); cases.append('production_manifest_tamper_rejected')
        baseline = json.loads((ENTRY / 'original0087-reference.json').read_bytes())
        assert baseline['numeric']['events'] == baseline['trajectory']['events'] == 20
        assert baseline['numeric']['labels'] == baseline['trajectory']['labels'] == 17307
        assert baseline['original_factors']['rows'] == 442
        assert baseline['original_factors']['atol'] == baseline['original_factors']['rtol'] == 1e-4
        assert baseline['native_streams']['all_original_streams_and_commit_chains_verified']
        source = (HERE / 'teacher3090_optimized_bootstrap.py').read_text()
        assert "actual_report['original_factors']['rows'] == 442" in source and "['factor_rows'] == 442" not in source.replace("value['factor_rows'] == 442", '')
        assert "execution.update(errors=execution['failures'], completed_report_count=len(execution['results']))" in source
        assert bootstrap.RESERVE == 454501766510; cases.append('real0087_report_schema_and_legacy_join_contract')
        # Stage source files only, then execute small synthetic structures in this Mac Python.
        package = REPO / 'docs/recover-before-fuse/teacher-a100-numeric-migration-20261026/inputs-published-readback.tar'
        with tarfile.open(package) as tar:
            runtime_tar = work / 'runtime-and-references.tar.gz'
            with runtime_tar.open('xb') as f:
                f.write(tar.extractfile('runtime-and-references.tar.gz').read())
        assert sha(runtime_tar) == bootstrap.RUNTIME_SHA
        row = next(r for r in actual['rows'] if r['sequence_id'] == '0087')
        runtime = work / 'runtime'; driver.stage_frozen_runtime(runtime_tar, runtime, actual['source_bindings'], row['source_task'])
        synthetic = load('offline_synthetic_preflight', ENTRY / 'linux_synthetic_preflight.py')
        synthetic.validate(runtime, work / 'synthetic-result.json', require_linux=False)
        report = json.loads((work / 'synthetic-result.json').read_bytes())
        assert report['passed'] and not report['Linux_admission_qualified'] and not report['real_sequence_or_model_executed']
        cases.append('actual_frozen_teacher_tree_four_positive_seven_negative_source_tolerance_restore')
    result = dict(kind='teacher3407_optimized_bootstrap_offline_controls_v1', passed=True, checks=cases,
                  bootstrap_sha256=sha(HERE / 'teacher3090_optimized_bootstrap.py'),
                  overlay_sha256=sha(HERE / 'optimized-source-overlay.tar'),
                  maximum_parallel_sequences=8, original_reserve_bytes=bootstrap.RESERVE,
                  Linux_admission_qualified=False, real_sequence_or_model_executed=False,
                  remote_changes=False, old_task_unchanged=True)
    with (HERE / 'bootstrap-software-controls.json').open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
