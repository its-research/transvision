"""Read six independent historical controls on one admitted Linux worker."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from threading import Lock
from urllib.parse import urlsplit
import zipfile

BINDINGS_SHA = '583100247c4078ec6f4a2c050cfc8909ec094637b0462f21cb7f99c61c70ac77'


def verify_control(row, census, evidence, census_sha):
    assert census['unit'] == row['unit'] and census['producer'] == row['task']
    assert census['registered_db'] == row['registered_db'] and census['bindings_sha256'] == BINDINGS_SHA
    assert census['events'] == row['case']['events'] and census['observations'] == row['case']['expected_original_factor_rows']
    assert census['component_counts_reconciled'] is True and census['top_level_unmapped_states'] == 0
    assert census['full_unit_acceptance'] is False and census['candidate_triggers_evaluated'] is False
    components, totals = census['by_component'], census['totals']
    assert len(components) == census['components'] == len({r['component'] for r in components})
    for field in ('retained_states', 'births', 'in_order', 'late_histories', 'late_history_steps',
                  'committed_state_charges', 'reconstructed_state_charges'):
        assert totals[field] == sum(r[field] for r in components)
    assert all(r['work_counts_agree'] is True and r['reconstructed_state_charges'] == r['committed_state_charges']
               for r in components)
    late = totals['late_histories']
    steps = totals['late_history_steps']
    assert totals['retained_states'] == totals['births'] + totals['in_order'] + late
    assert totals['committed_state_charges'] == totals['births'] + totals['in_order'] + steps
    assert evidence['late_histories'] == late and evidence['intermediate_CI_calls'] == steps - late
    assert evidence['numerical_replay_executed'] is (late > 0)
    assert type(evidence['nonpositive_intermediates']) is int
    assert 0 <= evidence['nonpositive_intermediates'] <= steps - late
    if late:
        assert evidence['kind'] == 'all_retained_late_histories_independently_recomputed'
        assert evidence['unit'] == row['unit'] and evidence['database'] == row['registered_db']
        assert evidence['census_sha256'] == census_sha and evidence['runtime_manifest_sha256'] == row['actual_manifest']['sha256']
        assert set(evidence['witness_controls']) == {'34', '43'}
        assert all(v['positive_equal_input_control'] is True and v['matches_frozen_full_mean_and_covariance'] is True
                   for v in evidence['witness_controls'].values())
        assert all(math.isfinite(evidence[k]) and evidence[k] >= 0
                   for k in ('max_abs_mean_error', 'max_abs_covariance_error'))
        assert evidence['full_unit_acceptance'] is False and evidence['all81_consistency_proven'] is False
    else:
        assert steps == evidence['nonpositive_intermediates'] == 0
        assert evidence['kind'] == 'no_late_histories_in_reconciled_census'


def run_check(command, directory, name, task, publish):
    log = directory / (name + '.log')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    with log.open('xb') as stream:
        status = subprocess.run([sys.executable, '-Bu', *map(str, command)], cwd=directory, env=env,
                                stdout=stream, stderr=subprocess.STDOUT).returncode
    if status:
        with publish:
            assert task.upload_artifact(name + '-log', log, wait_on_upload=True)
    return status


def run_case(task, root, stage, row, sample_sha, worker, publish):
    unit = row['unit']
    label = f'unit{unit}-ci'
    source = Task.get_task(task_id=row['task'])
    arc_pin, db_pin = row['archive'], row['registered_db']
    archive, db = stage / 'original.tar.gz', stage / 'sequence-0.sqlite'
    checked_download(source, arc_pin['key'], arc_pin, archive)
    with tarfile.open(archive) as bundle:
        member = sqlite_member(bundle, db_pin['bytes'])
        with bundle.extractfile(member) as src, db.open('xb') as dst:
            shutil.copyfileobj(src, dst, 1024**2)
    print('control archive extracted', unit, member.name, flush=True)
    output = stage / 'census.json'
    status = run_check([root / 'census.py', '--unit', unit, '--database', db,
                        '--bindings', root / 'historical-runtime-source-bindings.json', '--output', output],
                       stage, label + '-census', task, publish)
    if not output.is_file():
        raise RuntimeError(f'Unit {unit} census produced no receipt, exit {status}')
    census = json.loads(output.read_bytes())
    assert census['unit'] == unit and census['producer'] == source.id and census['registered_db'] == db_pin
    data = dict(worker=worker, sample_task=SAMPLE_TASK, sample_sha256=sample_sha,
                census_source_sha256=CENSUS_CODE_SHA, archive=arc_pin, census=census)
    census_path = stage / 'state-charges.json.gz'
    census_path.write_bytes(gzip.compress(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode(), mtime=0))
    census_sha = checksum(census_path)
    with publish:
        assert task.upload_artifact(label + '-state-charge-census', census_path, wait_on_upload=True)
    if status or census['component_counts_reconciled'] is not True:
        raise RuntimeError(f'Unit {unit} retained charges did not reconcile, exit {status}')
    if census['totals']['late_histories']:
        output = stage / 'late.json'
        status = run_check([root / 'verify_late_ci_histories.py', '--runtime-root', root / 'frozen-runtime',
                            '--census', census_path, '--census-sha256', census_sha, '--database', db,
                            '--witness', root / 'witness.tar.gz', '--output', output],
                           stage, label + '-late', task, publish)
        if status:
            raise RuntimeError(f'Unit {unit} late-history replay exited {status}')
        evidence = json.loads(output.read_bytes())
        evidence.update(kind='all_retained_late_histories_independently_recomputed', numerical_replay_executed=True)
    else:
        evidence = dict(kind='no_late_histories_in_reconciled_census', late_histories=0, intermediate_CI_calls=0,
                        nonpositive_intermediates=0, numerical_replay_executed=False)
    verify_control(row, census, evidence, census_sha)
    proof = dict(unit=unit, worker=worker, producer=source.id, census_sha256=census_sha, sample_task=SAMPLE_TASK,
                 sample_sha256=sample_sha, census_source_sha256=CENSUS_CODE_SHA, package_sha256=PACKAGE_SHA,
                 database=db_pin, archive=arc_pin, evidence=evidence, full_unit_acceptance=False,
                 all81_consistency_proven=False, requires_recursive_candidate_replay=evidence['nonpositive_intermediates'] > 0)
    with publish:
        upload_json(task, label + '-late-history-readback', stage, proof)
    print('control verified', unit, 'late histories', evidence['late_histories'], 'triggers', evidence['nonpositive_intermediates'], flush=True)


def main():
    assert __debug__ and sys.platform == 'linux' and sys.version_info[:2] == (3, 12)
    task = Task.init()
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert worker in POOLS and len(os.sched_getaffinity(0)) >= 4
    sample_sha = verify_predecessor()
    with tempfile.TemporaryDirectory(prefix='v2v-ci-sequence-controls-', dir='/clearml_agent_cache') as directory:
        root = Path(directory)
        extract_package(root)
        raw = gzip.decompress(base64.b64decode(CENSUS_CODE, validate=True))
        assert hashlib.sha256(raw).hexdigest() == CENSUS_CODE_SHA
        (root / 'census.py').write_bytes(raw)
        bindings = json.loads((root / 'historical-runtime-source-bindings.json').read_bytes())
        rows = {r['unit']: r for r in bindings['source_bound_units']}
        assert sorted(set(bindings['same_sequence_historical_controls']) - {52}) == list(UNITS)
        sizes = sorted((rows[u]['archive']['bytes'] + rows[u]['registered_db']['bytes'] for u in UNITS), reverse=True)
        assert shutil.disk_usage(root).free > sum(sizes[:4]) + 128 * 1024**2
        publish = Lock()
        def run_one(unit):
            with tempfile.TemporaryDirectory(prefix=f'unit{unit}-', dir=root) as stage:
                run_case(task, root, Path(stage), rows[unit], sample_sha, worker, publish)
        failures = {}
        with ThreadPoolExecutor(max_workers=4) as executor:
            runs = {executor.submit(run_one, u): u for u in UNITS}
            for future in as_completed(runs):
                unit = runs[future]
                try:
                    future.result()
                except Exception as exc:
                    failures[unit] = f'{type(exc).__name__}: {exc}'
                    print('control incomplete', unit, failures[unit], flush=True)
        task.flush(wait_for_uploads=True)
        if failures:
            raise RuntimeError(str(failures))
    task.mark_completed()


if __name__ == '__main__':
    main()
