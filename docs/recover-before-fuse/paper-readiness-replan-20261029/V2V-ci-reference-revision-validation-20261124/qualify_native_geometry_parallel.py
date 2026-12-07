"""Register and read back a bounded serial/parallel geometry timing control."""
import argparse
import hashlib
from inspect import getsource
import json
import math
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from audit_native_baseline_inputs import COMPOSITION, original_path
from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from dispatch_native_geometry import ROOT, PARENT, asset, register_inputs
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_m1_readback import worker_inputs
from prepare_control_census import register_derived_task
from v2v_worker_batch import require_batch

GROUPS = [0, 2, 4, 8]
PREFIX_EVENTS = 4
SEQUENCE_PROCESSES = 2
ARTIFACT = 'geometry-parallel-qualification'
OUTPUTS = 'geometry-parallel-qualification-outputs'
FILES = ('plan.json', 'predictions.jsonl', 'audit.jsonl')


def select_events(schedule):
    sequences = sorted({row['sequence_id'] for row in schedule})
    assert len(sequences) == 9
    selected = (sequences[0], sequences[4], sequences[8])
    prefixes = {seq: [row for row in schedule if row['sequence_id'] == seq][:PREFIX_EVENTS]
                for seq in selected}
    assert all(len(rows) == PREFIX_EVENTS for rows in prefixes.values())
    return [row for row in schedule if row in prefixes.get(row['sequence_id'], ())]


WORKER = """
from multiprocessing import get_context
import time


def run(group, root, mode):
    from assemble_native_sequence_replay import event_digest
    from run_native_geometry import geometry_replay, native_ci, prepare_case
    from run_native_geometry_parallel import (admit_workers, initialize_sequence_worker,
                                              parallel_replay)
    cache, schedule, configuration, binding, _, _ = prepare_case(group, root)
    events = select_events(schedule)
    output = root / f'qualification-{mode}-{group}'
    budget = admit_workers(SEQUENCE_PROCESSES, len(CASES))
    print('GEOMETRY_QUALIFICATION_START', mode, group, len(events), os.getpid(), flush=True)
    start = time.monotonic()
    if mode == 'serial':
        from transvision.models.event_track_v2x.forest_potentials import GeometryForestScorer
        from transvision.models.event_track_v2x.paper_protocol import PaperProtocol

        initialize_sequence_worker()
        with native_ci() as counts:
            result = geometry_replay(cache, events, output,
                                     protocol=PaperProtocol('v2v4real', 'official_test',
                                                            evaluation_class='vehicle'),
                                     configuration=configuration,
                                     scorer=GeometryForestScorer(
                                         process_noise=configuration['state']['process_noise']),
                                     model_binding=binding)
        pids = {seq: os.getpid() for seq in result['databases']}
    else:
        result, receipts = parallel_replay(cache, events, output, configuration, binding,
                                          SEQUENCE_PROCESSES)
        counts = {key: sum(row[key] for row in receipts.values()) for key in ('calls', 'fallbacks')}
        pids = {seq: receipt['pid'] for seq, receipt in receipts.items()}
    elapsed = time.monotonic() - start
    print('GEOMETRY_QUALIFICATION_STEP', mode, group, len(events), len(events), elapsed, flush=True)
    return dict(group=group, events=len(events), schedule_sha256=event_digest(events),
                full_schedule_sha256=sha(root / json.loads((root/'inputs.json').read_bytes())[group]['schedule']),
                cache_sha256=cache.manifest_sha256, seconds=elapsed, budget=budget,
                coordinator_pid=os.getpid(), pids=pids, ci=counts,
                files={k: result['files'][k] for k in FILES},
                databases=result['databases'])


if __name__ == '__main__':
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V native geometry parallel qualification',
                     auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='v2v-geometry-qualification-') as scratch:
        root = Path(scratch)
        for record in INPUT.values():
            with tarfile.open(download(record)) as archive:
                archive.extractall(root, filter='data')
        os.environ.update(PYTHONPATH=str(root), OPENBLAS_NUM_THREADS='1',
                          OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        sys.path.insert(0, str(root))
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cryptography'], check=True)
        phases = {}
        for phase in ('serial', 'parallel'):
            with ProcessPoolExecutor(len(CASES), mp_context=get_context('spawn')) as pool:
                pending = [pool.submit(run, group, root, phase) for group in CASES]
                phases[phase] = [future.result() for future in pending]
        receipt = root / 'geometry-parallel-qualification.json'
        receipt.write_text(json.dumps(dict(task=task.id, inputs=INPUT, phases=phases)) + chr(10))
        archive_path = root / 'geometry-parallel-qualification-outputs.tar.gz'
        with tarfile.open(archive_path, 'w:gz', compresslevel=2) as archive:
            for phase, rows in phases.items():
                for row in rows:
                    folder = root / f"qualification-{phase}-{row['group']}"
                    for name in (*FILES, *(db['path'] for db in row['databases'].values())):
                        archive.add(folder / name, arcname=f'{folder.name}/{name}', recursive=False)
        assert task.upload_artifact(OUTPUTS, archive_path, wait_on_upload=True)
        assert task.upload_artifact(ARTIFACT, receipt, wait_on_upload=True)
    task.close()
"""


def source(inputs):
    constants = f'\n{PREFIX_EVENTS=}\n{SEQUENCE_PROCESSES=}\n{FILES=}\n{ARTIFACT=}\n{OUTPUTS=}\n'
    text = PREAMBLE.replace('[1337, 2027, 3407]', repr(GROUPS))
    text = (text.replace('__INPUT__', repr(inputs)).replace('__OVERRIDES__', '{}')
            + constants + '\n' + getsource(select_events) + WORKER)
    compile(text, 'qualify_native_geometry_worker.py', 'exec')
    return text


def validate(receipt, task_id, inputs, audit):
    assert receipt['task'] == task_id and receipt['inputs'] == inputs
    phases = receipt['phases']
    assert set(phases) == {'serial', 'parallel'}
    assert hashlib.sha256(COMPOSITION.read_bytes()).hexdigest() == audit['composition_sha256']
    schedules = {row['schedule']['sha256']: row['schedule']
                 for row in json.loads(COMPOSITION.read_bytes())['runs']
                 if row['split'] == 'official_test'}
    assert all(len({row['coordinator_pid'] for row in phase}) == len(GROUPS) for phase in phases.values())
    matches = {}
    for group, serial, parallel in zip(GROUPS, phases['serial'], phases['parallel'], strict=True):
        reference = audit['groups'][group]
        assert serial['group'] == parallel['group'] == group
        assert serial['events'] == parallel['events'] == 3 * PREFIX_EVENTS
        assert serial['full_schedule_sha256'] == parallel['full_schedule_sha256'] == reference['schedule_sha256']
        assert serial['cache_sha256'] == parallel['cache_sha256'] == reference['cache_manifest_sha256']
        path = original_path(schedules[reference['schedule_sha256']])
        with path.open() as stream:
            events = select_events([json.loads(line) for line in stream])
        canonical = json.dumps(events, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert serial['schedule_sha256'] == hashlib.sha256(canonical).hexdigest()
        for key in ('schedule_sha256', 'files', 'databases', 'ci', 'budget'):
            assert serial[key] == parallel[key], (group, key)
        assert set(serial['pids']) == set(parallel['pids']) == set(serial['databases']) == {r['sequence_id'] for r in events}
        assert set(serial['pids'].values()) == {serial['coordinator_pid']}
        assert len(set(parallel['pids'].values())) == SEQUENCE_PROCESSES
        assert parallel['coordinator_pid'] not in parallel['pids'].values()
        assert len(serial['databases']) == 3
        assert serial['ci']['calls'] > 0 and 0 <= serial['ci']['fallbacks'] <= serial['ci']['calls']
        assert all(math.isfinite(row['seconds']) and row['seconds'] > 0 for row in (serial, parallel))
        assert set(serial['files']) == set(FILES)
        assert {db['path'] for db in serial['databases'].values()} == {f'sequence-{i}.sqlite' for i in range(3)}
        budget = serial['budget']
        assert budget['active_cohorts'] == len(GROUPS) and budget['per_cohort'] == SEQUENCE_PROCESSES
        capacities = [budget['affinity_cpus']]
        for quota in budget['cpu_max']:
            maximum, period = quota.split()
            assert int(period) > 0
            if maximum != 'max':
                capacities.append(int(maximum) // int(period))
        assert budget['cpu_max'] and budget['capacity'] == min(capacities) >= len(GROUPS) * SEQUENCE_PROCESSES
        matches[group] = dict(serial_seconds=serial['seconds'], parallel_seconds=parallel['seconds'],
                              speedup=serial['seconds'] / parallel['seconds'], pids=parallel['pids'])
    return matches


def verify_outputs(archive_path, phases):
    expected = {}
    for phase, rows in phases.items():
        for row in rows:
            pins = dict(row['files'])
            pins.update((db['path'], db['sha256']) for db in row['databases'].values())
            expected.update((f"qualification-{phase}-{row['group']}/{name}", pin)
                            for name, pin in pins.items())
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            assert member.isfile() and member.name in expected, member.name
            with archive.extractfile(member) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert actual == expected.pop(member.name), member.name
    assert not expected, sorted(expected)


def main(enqueue):
    client = CoverageReader()
    owner = json.loads((OUT/'m1-upload.json').read_bytes())['task']
    inputs = dict(base=asset(client.get_task(owner), 'm1-inputs'),
                  geometry=asset(client.get_task(register_inputs(True)), 'geometry-inputs'))
    program = source(inputs)
    sha = hashlib.sha256(program.encode()).hexdigest()
    task = register_derived_task(client, client.get_task(PARENT),
                                 f'V2V native geometry parallel qualification {sha[:12]}',
                                 'qualify_native_geometry_worker.py', program)
    require_batch(task)
    print(task['id'], task['status'], sha, flush=True)
    advance(client, task, inputs, sha, idle_queue(client) if enqueue else None)


def advance(client, task, inputs, sha, queue=None):
    if task['status'] == 'created' and queue is not None:
        require_batch(task)
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
        print('queued', queue['name'], flush=True)
        return GROUPS
    if task['status'] != 'completed':
        return None
    record = metadata_for(task, ARTIFACT)
    outputs = metadata_for(task, OUTPUTS)
    output = ROOT/'native-geometry-worker-qualification.json'
    if output.exists():
        previous = json.loads(output.read_bytes())
        if (previous['task'],previous['script_sha256'],previous['receipt_sha256'],previous['outputs_sha256']) == (
                task['id'],sha,record['hash'],outputs['hash']):
            return None
    raw = client.read_artifact(record)
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (record['content_size'], record['hash'])
    receipt = json.loads(raw)
    audit = json.loads((ROOT/'native-baseline-input-audit.json').read_bytes())
    result = validate(receipt, task['id'], inputs, audit)
    with TemporaryDirectory() as scratch:
        archive = Path(scratch) / 'outputs.tar.gz'
        download_verified(client, outputs, archive)
        verify_outputs(archive, receipt['phases'])
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(dict(task=task['id'], worker=task['last_worker'], script_sha256=sha,
        receipt_sha256=record['hash'], outputs_sha256=outputs['hash'],
        events_per_group=3*PREFIX_EVENTS, cohorts=result), indent=2)+'\n')
    pending.replace(output)
    print(output, flush=True)
    return None


def advance_registered(client, queue=None):
    path = ROOT/'native-m1-training-current.json'
    if not path.exists():
        return None
    section = json.loads(path.read_bytes()).get('native_geometry',{})
    pin = section.get('sequence_assembly_control',{}).get('worker_qualification')
    if not pin:
        return None
    task = client.get_task(pin['task'])
    sha = hashlib.sha256(task['script']['diff'].encode()).hexdigest()
    if (task['parent'] != PARENT or sha != pin['script_sha256']
            or pin['cohorts'] != GROUPS):
        raise ValueError('registered geometry validation does not match its worker program')
    return advance(client,task,worker_inputs(task,'INPUT'),sha,queue)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enqueue', action='store_true')
    main(parser.parse_args().enqueue)
