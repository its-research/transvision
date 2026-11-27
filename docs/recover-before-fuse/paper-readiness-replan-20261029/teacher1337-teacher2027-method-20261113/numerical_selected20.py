"""Run independent selected20 acceptance in a ClearML worker after full readback."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from clearml import Task

import shared_source_admission as shared
from readback_selected20 import PRODUCER, SELECTED, metadata, upload_report
from verify_selected20_sequence import load_clearml_readback, load_forward_rows, publish_sequence, stage_rank, verify_sequence


def stage_inputs(base, plan):
    assert sys.platform == 'linux' and not sys.flags.optimize
    assert not any(path.is_symlink() for path in (shared.R, *shared.R.parents))
    shared.R.mkdir(parents=True, exist_ok=False)
    supplement = base / 'supplement'
    supplement.mkdir()
    (base / 'reports').mkdir()

    cache_spec = shared.ASSETS[1]
    cache = plan['cache_archive']
    assert (cache['task'], cache['key'], cache['bytes'], cache['sha256']) == (
        cache_spec['task'], cache_spec['key'], cache_spec['size'], cache_spec['sha'],
    )
    common_path, cache_path = base / 'common.tar', base / 'cache.tar.gz'
    shared.download(shared.ASSETS[0], common_path)
    shared.download(cache_spec, cache_path)
    with tarfile.open(common_path, 'r:') as archive:
        member = archive.getmember('transport-plan.json')
        assert member.isfile() and 0 < member.size < 128 * 1024
        with archive.extractfile(member) as stream:
            raw = stream.read()
    assert hashlib.sha256(raw).hexdigest() == shared.PLAN_SHA
    transport = json.loads(raw)
    pins = {entry['member']: entry for entry in transport['files']}
    assert len(pins) == len(transport['files']) == 77
    pins['transport-plan.json'] = {'bytes': len(raw), 'sha256': shared.PLAN_SHA}

    def common_destination(name):
        if name.startswith('namespace/'):
            return shared.target(shared.R, name.removeprefix('namespace/'))
        return shared.target(supplement, name)

    with tarfile.open(common_path, 'r:') as archive:
        shared.extract(archive, pins, common_destination)
    manifest = supplement / 'inputs/input-manifest.json'
    assert shared.sha(manifest) == shared.INPUT_SHA
    prefix = transport['cache']['destination_parent']
    cache_pins = {
        entry['name'][len(prefix):]: entry for entry in json.loads(manifest.read_bytes())['files']
        if entry['name'].startswith(prefix)
    }
    assert len(cache_pins) == 32677
    with tarfile.open(cache_path, 'r:gz') as archive:
        shared.extract(archive, cache_pins, lambda name: shared.target(shared.R / prefix, name))

    subprocess.run([sys.executable, '-B', shared.__file__, '--child', str(base)], check=True)
    return supplement


def frozen_oracles():
    source_dir = shared.R / 'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
    entry = source_dir / 'accept_final_refit_capacity_teacher.py'
    sys.path.insert(0, str(source_dir))
    spec = importlib.util.spec_from_file_location('selected20_frozen_acceptance', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    driver, oracles = module.modules()
    checkpoint = shared.R / 'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint'
    admission = oracles['cache203'].CacheAdmission(1337, checkpoint)
    assert admission.binding == shared.EXPECTED_BINDING
    return driver, oracles, admission


def process_capacity(resources, count):
    cores = len(resources['affinity_observed'])
    quota, period = resources['cpu.max'].split()
    if quota != 'max':
        cores = min(cores, max(1, int(quota) // int(period)))
    available = resources['MemAvailable']
    limit = resources['memory.max']
    if limit != 'max':
        current = int(Path('/sys/fs/cgroup/memory.current').read_text())
        available = min(available, int(limit) - current)
    # Two worker registrations share the host. Budget conservatively for both pools.
    memory_slots = max(1, (available - shared.RESERVE) // (2 * 16 * 1024**3))
    return min(count, max(1, cores // 2), memory_slots)


def initialize_oracles():
    global process_oracles
    process_oracles = frozen_oracles()


def verify_in_process(sequence, rank, base, summary, rank_readback, plan, reference_rows):
    def progress(value):
        print(json.dumps(dict(value, sequence_id=sequence, rank=rank)), flush=True)
    return verify_sequence(sequence, base / f'rank-{rank}' / sequence,
                           summary, rank_readback, plan, reference_rows,
                           *process_oracles, progress)


def parallel_sequences(rank, base, summary, rank_readback, plan, references, resources, sequences):
    capacity = process_capacity(resources, len(sequences))
    print(json.dumps(dict(rank=rank, sequence_processes=capacity, sequences=sequences)), flush=True)
    with ProcessPoolExecutor(max_workers=capacity, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_oracles) as workers:
        futures = {workers.submit(verify_in_process, sequence, rank, base, summary, rank_readback,
                                  plan, references[sequence]): sequence for sequence in sequences}
        for future in as_completed(futures):
            yield futures[future], future.result()


def verify_rank(task, rank, root, summary, rank_readback, plan, references, resources):
    producer = stage_rank(rank, root, summary, rank_readback)
    sequences = SELECTED[rank::4]
    reports = {}
    for sequence, result in parallel_sequences(rank, root, summary, rank_readback, plan,
                                               references, resources, sequences):
        assert sequence in sequences and sequence not in reports
        assert result['sequence_accepted'] is True and result['sequence_id'] == sequence
        reports[sequence] = publish_sequence(task, sequence, root, summary, result)
    assert set(reports) == set(sequences)
    producer.reload()
    assert str(producer.status) == 'completed'
    assert metadata(producer.artifacts[f'replay-rank{rank}']) == rank_readback['artifact']
    return reports


def main():
    if sys.flags.optimize:
        raise RuntimeError('The frozen acceptance assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readback-task', required=True)
    parser.add_argument('--rank', required=True, type=int, choices=range(4))
    args = parser.parse_args()
    task = Task.init(
        project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name=f'teacher1337 selected20 independent numerical rank {args.rank}',
        reuse_last_task_id=False, auto_connect_frameworks=False, auto_connect_arg_parser=False,
        output_uri=shared.DEST,
    )
    summary, ranks = load_clearml_readback(args.readback_task)
    producer = Task.get_task(task_id=PRODUCER)
    plan = json.loads(producer.get_parameters()['General/plan'])
    native = Path('/clearml_agent_cache')
    resources = shared.resources(os.environ.get('CLEARML_WORKER_ID'))
    assert resources['native_filesystem'] == 'xfs'
    rank_files = ranks[args.rank]['files']
    staging_bytes = sum(pin['bytes'] for files in rank_files.values() for pin in files.values())
    required_bytes = resources['required_free_bytes_by_device'][native.stat().st_dev] + staging_bytes
    if resources['native_free_bytes'] < required_bytes:
        raise RuntimeError(f'Rank {args.rank} requires {required_bytes} free bytes on native XFS')
    print(json.dumps(dict(phase='numerical_resource_admission', rank=args.rank,
                          staged_bytes=staging_bytes, required_bytes=required_bytes,
                          free_bytes=resources['native_free_bytes'])), flush=True)
    base = native / ('rbf1337-numerical-' + task.id)
    base.mkdir(exist_ok=False)
    supplement = stage_inputs(base, plan)
    source_proof = base / 'reports/source-binding.json'
    source_proof_pin = upload_report(task, 'numerical-source-binding', source_proof)
    references = load_forward_rows(plan, supplement / 'reference')
    reports = verify_rank(task, args.rank, base, summary, ranks[args.rank], plan, references, resources)
    assert set(reports) == set(SELECTED[args.rank::4])
    output = base / 'numerical-summary.json'
    output.write_text(json.dumps(dict(
        producer=PRODUCER, readback_task=args.readback_task, numerical_task=task.id,
        rank=args.rank, production_recipe_SHA256=summary['production_recipe_SHA256'],
        source_binding=source_proof_pin, sequence_reports=reports, rank_accepted=True,
    ), indent=2, allow_nan=False))
    upload_report(task, 'numerical-summary', output)
    task.close()


if __name__ == '__main__':
    main()
