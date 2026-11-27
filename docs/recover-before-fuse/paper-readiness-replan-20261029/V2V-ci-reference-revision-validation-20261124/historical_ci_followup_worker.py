"""Run independent readbacks on a verified four-card Linux worker.

The controller prepends the hash-checked package, fixed task identities, and the
previously registered transport and sample-readback functions to this module.
"""
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit
import zipfile

import requests
from clearml import Task
from clearml.backend_api.session import Session


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def artifact_pin(artifact):
    return dict(bytes=artifact.size, sha256=artifact.hash)


def upload_json(task, key, work, data):
    path = work / (key + '.json')
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False, indent=2, sort_keys=True)
        stream.write('\n')
    assert task.upload_artifact(key, path, wait_on_upload=True)


def extract_package(root):
    body = base64.b64decode(PACKAGE, validate=True)
    assert hashlib.sha256(body).hexdigest() == PACKAGE_SHA
    with zipfile.ZipFile(io.BytesIO(body)) as bundle:
        assert len(bundle.namelist()) == len(FILES) and set(bundle.namelist()) == set(FILES)
        for name, expected in FILES.items():
            loc = Path(name)
            assert not loc.is_absolute() and '..' not in loc.parts
            content = bundle.read(name)
            assert len(content) == expected['bytes'] and hashlib.sha256(content).hexdigest() == expected['sha256']
            path = root / loc
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open('xb') as output:
                output.write(content)


def sqlite_member(archive, size, exact_name=None):
    members = []
    seen = set()
    for member in archive:
        path = Path(member.name)
        assert not path.is_absolute() and '..' not in path.parts and member.name not in seen
        assert member.isdir() or member.isfile()
        seen.add(member.name)
        if member.isfile() and path.name == 'sequence-0.sqlite':
            members.append(member)
    item, = members
    assert item.size == size and (exact_name is None or item.name == exact_name)
    return item


def verify_original35(task, work, route):
    original = route['original']
    pin = original['partial']
    source = Task.get_task(task_id=original['task'])
    assert source.id == pin['task']
    path = work / 'original35.tar.gz'
    checked_download(source, pin['key'], pin, path)
    expected = original['staged_database']
    with tarfile.open(path) as bundle:
        member = sqlite_member(bundle, expected['bytes'], 'complete-unit-0035/replay/sequence-0.sqlite')
        with bundle.extractfile(member) as stream:
            member_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert member_sha == expected['sha256']
    upload_json(task, 'unit35-original-archive-database-member', work, dict(
        unit=35, worker=WORKER, original_archive=pin, member=member.name, member_bytes=member.size,
        member_sha256=member_sha, checkpoint_task=route['checkpoint']['task'],
        checkpoint_input_sha256=expected['sha256'], archived_and_staged_database_bytes_match=True,
        production_routes_sha256=FILES['historical-resumed-ci-routes.json']['sha256'], full_unit_acceptance=False))
    print('unit35 registered archive member matches the diagnostic input', flush=True)


def verify_late52(task, work, census_path, census, sample_sha):
    bound = json.loads((work / 'historical-runtime-source-bindings.json').read_bytes())
    row, = [r for r in bound['source_bound_units'] if r['unit'] == 52]
    result = work / 'late-history-numerics.json'
    if census['totals']['late_histories'] == 0:
        assert census['totals']['late_history_steps'] == 0
        evidence = dict(kind='no_late_histories_in_reconciled_census', late_histories=0, intermediate_CI_calls=0,
                        nonpositive_intermediates=0, numerical_replay_executed=False)
    else:
        p = row['archive']
        assert shutil.disk_usage(work).free > p['bytes'] + row['registered_db']['bytes'] + 64 * 1024**2
        source = Task.get_task(task_id=row['task'])
        with tempfile.TemporaryDirectory(prefix='state52-', dir=work) as temporary:
            stage = Path(temporary)
            archive = stage / 'original.tar.gz'
            checked_download(source, p['key'], p, archive)
            database = stage / 'sequence-0.sqlite'
            with tarfile.open(archive) as bundle:
                member = sqlite_member(bundle, row['registered_db']['bytes'])
                with bundle.extractfile(member) as src, database.open('xb') as dst:
                    shutil.copyfileobj(src, dst, 1024**2)
            args = [sys.executable, '-Bu', str(work / 'verify_late_ci_histories.py'),
                    '--runtime-root', str(work / 'frozen-runtime'), '--census', str(census_path),
                    '--census-sha256', checksum(census_path), '--database', str(database),
                    '--witness', str(work / 'witness.tar.gz'), '--output', str(result)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            log = work / 'late-history.log'
            with log.open('xb') as out:
                exit_code = subprocess.run(args, cwd=work, env=env, stdout=out, stderr=subprocess.STDOUT).returncode
            assert task.upload_artifact('unit52-ci-late-history-log', log, wait_on_upload=True)
            if exit_code:
                raise RuntimeError(f'Unit 52 numerical replay exited {exit_code}')
        evidence = json.loads(result.read_bytes())
        assert evidence['unit'] == 52 and evidence['database'] == row['registered_db']
        assert evidence['late_histories'] == census['totals']['late_histories']
        assert evidence['intermediate_CI_calls'] == census['totals']['late_history_steps'] - evidence['late_histories']
        assert not evidence['full_unit_acceptance'] and not evidence['all81_consistency_proven']
        assert set(evidence['witness_controls']) == {'34', '43'}
        evidence.update(kind='all_retained_late_histories_independently_recomputed', numerical_replay_executed=True)
    upload_json(task, 'unit52-ci-late-history-readback', work, dict(
        unit=52, worker=WORKER, census_task=CENSUS_TASK, census_sha256=checksum(census_path), sample_task=SAMPLE_TASK,
        sample_sha256=sample_sha, package_sha256=PACKAGE_SHA, database=row['registered_db'], archive=row['archive'],
        requires_recursive_candidate_replay=evidence['nonpositive_intermediates'] > 0,
        evidence=evidence, all81_consistency_proven=False, full_unit_acceptance=False))
    print('unit52 verified late histories', evidence['late_histories'], 'triggers', evidence['nonpositive_intermediates'], flush=True)


def main():
    global WORKER
    assert __debug__ and sys.platform == 'linux' and sys.version_info[:2] == (3, 12)
    task = Task.init()
    WORKER = Task.get_task(task_id=task.id).data.last_worker
    assert WORKER in POOLS
    parent = Task.get_task(task_id=CENSUS_TASK)
    assert getattr(parent.status, 'value', parent.status) == 'completed'
    assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest() == CENSUS_SCRIPT
    sample_sha = verify_predecessor()
    with tempfile.TemporaryDirectory(prefix='v2v-historical-ci-', dir='/clearml_agent_cache') as temporary:
        work = Path(temporary)
        extract_package(work)
        census_path = work / 'charge-census.json.gz'
        key = 'unit52-ci-state-charge-census'
        art = parent.artifacts[key]
        assert 0 < art.size <= 2_500_000
        checked_download(parent, key, artifact_pin(art), census_path)
        data = json.loads(gzip.decompress(census_path.read_bytes()))
        census = data['census']
        source = json.loads((work / 'historical-runtime-source-bindings.json').read_bytes())
        row, = [r for r in source['source_bound_units'] if r['unit'] == 52]
        assert data['sample_task'] == SAMPLE_TASK and data['sample_sha256'] == sample_sha
        assert data['archive'] == row['archive'] and census['registered_db'] == row['registered_db']
        assert census['producer'] == row['task'] and census['unit'] == 52 and census['component_counts_reconciled'] is True
        assert census['bindings_sha256'] == FILES['historical-runtime-source-bindings.json']['sha256']
        assert census['events'] == row['case']['events'] and census['observations'] == row['case']['expected_original_factor_rows']
        route, = [r for r in json.loads((work / 'historical-resumed-ci-routes.json').read_bytes())['units'] if r['unit'] == 35]
        failures = []
        try:
            with tempfile.TemporaryDirectory(prefix='member35-', dir=work) as directory:
                verify_original35(task, Path(directory), route)
        except Exception as exc:
            failures.append(f'unit35 {type(exc).__name__}: {exc}')
        try:
            verify_late52(task, work, census_path, census, sample_sha)
        except Exception as exc:
            failures.append(f'unit52 {type(exc).__name__}: {exc}')
        task.flush(wait_for_uploads=True)
        if failures:
            raise RuntimeError(' | '.join(failures))
    task.mark_completed()


if __name__ == '__main__':
    main()

