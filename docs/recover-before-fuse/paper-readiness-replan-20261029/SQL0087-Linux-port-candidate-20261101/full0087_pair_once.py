"""Prepared exact-input original/cached fresh-state pair, no live task switch."""
from pathlib import Path
import argparse
import contextlib
import datetime
import importlib.util
import importlib.metadata
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import scoped_row_cache as cache

P = Path(__file__).resolve().parent
OUTPUT = Path('/Volumes/Data/test/recover-before-fuse/teacher3407-SQL0087-Linux-output-20261101/once')


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def validate_grant(path, expected_sha):
    assert cache.sha(path) == expected_sha
    value = json.loads(Path(path).read_bytes())
    expected = dict(kind='direct_human_full0087_fresh_SQL_pair_once_v1', approved=True,
                    entry_sha256=cache.sha(__file__),
                    preparation_sha256=cache.sha(P / 'full0087-pair-preparation.json'), output=str(OUTPUT))
    assert value == expected and set(value) == set(expected)
    assert all(type(value[k]) is type(v) for k, v in expected.items())
    return value


def checked_preparation():
    prep = json.loads((P / 'full0087-pair-preparation.json').read_bytes())
    runtime = prep['runtime']
    assert sys.executable == runtime['executable'] and sys.version == runtime['version']
    assert importlib.metadata.version('numpy') == runtime['numpy_version']
    assert {k: os.environ.get(k) for k in runtime['inherited_selected_environment']} == runtime['inherited_selected_environment']
    for item in prep['sources'].values():
        path = Path(item['path'])
        assert not any(q.is_symlink() for q in (path, *path.parents))
        assert path.stat().st_size == item['bytes'] and cache.sha(path) == item['sha256']
    assert prep['expected'] == dict(sequence='0087', states=2773, events=20, predictions=1261)
    assert prep['ATOL_RTOL'] == [1e-8, 1e-8]
    return prep


def observed_thread_pools(prep):
    import numpy
    from runtime_readonly import inspect_numpy_blas
    pools=inspect_numpy_blas(numpy)
    return [dict(path=r['path'],sha256=r['sha256'],configured_threads=r['interfaces'][0]['threads'],RTLD_NOLOAD=r['RTLD_NOLOAD']) for r in pools]


def child(grant_path, grant_sha):
    validate_grant(grant_path, grant_sha)
    claim = json.loads((OUTPUT / 'attempt-claim.json').read_bytes())
    assert claim['grant_sha256'] == grant_sha and claim['entry_sha256'] == cache.sha(__file__)
    prep = checked_preparation()
    assert not (OUTPUT / 'baseline-report.json').exists() and not (OUTPUT / 'candidate-report.json').exists()
    spec = importlib.util.spec_from_file_location('frozen_fresh_full0087_SQL_pair', prep['sources']['oracle']['path'])
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    before_environment = dict(os.environ)
    before_threads = observed_thread_pools(prep)
    original_kernel = original.Kernel
    measured = {}
    reports = {}
    database = prep['sources']['database']
    for arm in ('baseline', 'candidate'):
        wall, cpu = time.monotonic(), time.process_time()
        manager = cache.bind_original_kernel_io(original) if arm == 'candidate' else contextlib.nullcontext(None)
        with manager as proof:
            def progress(value):
                with (OUTPUT / 'progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(at=now(), arm=arm, progress=value), allow_nan=False) + '\n')
            result = original.verify_database(database['path'], database['sha256'], progress)
        measured[arm] = dict(wall_seconds=time.monotonic() - wall,
                             CPU_seconds=time.process_time() - cpu, cache_proof=proof)
        reports[arm] = result
        write(OUTPUT / (arm + '-report.json'), result)
        assert original.Kernel is original_kernel
    assert reports['baseline'] == reports['candidate']
    for result in reports.values():
        assert all(result[k] == v for k, v in prep['expected'].items())
        assert result['atol'] == result['rtol'] == 1e-8
        assert result['stored_states_and_chosen_outputs_checked'] is True
        assert result['paper_performance_complete'] is False
    after_threads = observed_thread_pools(prep)
    assert before_environment == dict(os.environ) and before_threads == after_threads
    checked_preparation()
    write(OUTPUT / 'pair-result.json', dict(kind='full0087_fresh_SQL_pair_result_v1', at=now(),
        reports_exact=True, expected=prep['expected'], measured=measured,
        observed_candidate_faster=measured['candidate']['wall_seconds'] < measured['baseline']['wall_seconds'],
        configured_thread_pools=before_threads, thread_settings_unchanged=True,
        GPU_mask_added=False, CPU_RAM_affinity_caps_added=False,
        process_lifetime_peak_RSS_bytes_not_arm_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        benchmark_environment='Linux_observed_inherited_resources_not_formal_three_repeat_resource_measurement',
        history_max_abs_error_is_diagnostic_not_added_tolerance_gate=True,
        scientific_acceptance=False, live_task_switch_authorized=False,
        entry_sha256=cache.sha(__file__), preparation_sha256=cache.sha(P / 'full0087-pair-preparation.json'),
        reports={arm: dict(path=str(OUTPUT / (arm + '-report.json')),
                           sha256=cache.sha(OUTPUT / (arm + '-report.json'))) for arm in reports}))


def supervise(grant_path, grant_sha):
    validate_grant(grant_path, grant_sha)
    checked_preparation()
    assert not OUTPUT.exists(), 'prior attempt exists; no automatic retry'
    assert sys.platform=='linux'
    mem_available=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
    assert mem_available>8*1024**3 and shutil.disk_usage(OUTPUT.parent).free>1024**3
    pressure='Linux MemAvailable_bytes='+str(mem_available)
    OUTPUT.mkdir()
    write(OUTPUT / 'attempt-claim.json', dict(grant_sha256=grant_sha, entry_sha256=cache.sha(__file__),
        actual_started=now(), resource_admission=dict(memory_pressure=pressure, disk_free_bytes=shutil.disk_usage(OUTPUT.parent).free),
        resource_limits_added=False, automatic_retry=False))
    started, wall = now(), time.monotonic()
    with (OUTPUT / 'child.log').open('x') as log:
        process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--child',
                                   '--grant', str(Path(grant_path).resolve()), '--grant-sha256', grant_sha],
                                   stdout=log, stderr=subprocess.STDOUT)
        write(OUTPUT / 'actual-child-start.json', dict(at=started, PID=process.pid))
        code = process.wait()
    write(OUTPUT / 'process-exit.json', dict(actual_started=started, finished=now(), PID=process.pid,
        exit_code=code, signal=-code if code < 0 else None, wall_seconds=time.monotonic()-wall,
        automatic_retry=False, scientific_acceptance=False))
    return 0 if code == 0 else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--grant', type=Path, required=True)
    parser.add_argument('--grant-sha256', required=True)
    parser.add_argument('--child', action='store_true')
    args = parser.parse_args()
    if args.child:
        try:
            child(args.grant, args.grant_sha256)
        except BaseException:
            traceback.print_exc()
            sys.exit(1)
    else:
        sys.exit(supervise(args.grant, args.grant_sha256))
