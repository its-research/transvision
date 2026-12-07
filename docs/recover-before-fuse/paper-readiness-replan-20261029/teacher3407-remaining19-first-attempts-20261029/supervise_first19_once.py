"""Detached supervision for nineteen never-started original five-scope checks.

Only orchestration is new. Frozen runner/collector, inputs, numerical functions,
tolerances and environment remain unchanged. No retry, signal to other tasks,
GPU mask, resource cap, remote operation or source deletion is performed.
Missing supervisor terminal evidence is unknown, never permission to relaunch.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
P = HERE.parent
T = P / 'priority-source-aware-transition'
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PYTHON = BASE / 'V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
RUNNER = T / 'run_remaining_five_scope_sequence_once.py'
COLLECTOR = T / 'collect_remaining_five_scope_sequence.py'
ORIGINAL_IO = T / 'run_original_five_scopes_once.py'
OLD_PLAN = T / 'remaining36-five-scope-first-attempts-20261029/plan.json'
INDEX = T / 'five-scope-progress-20261029T2346-collected0056.json'
SEQUENCES = ('0049','0025','0070','0001','0057','0008','0066','0000','0055',
             '0036','0060','0033','0093','0004','0054','0005','0040','0094','0002')
PINS = {
    RUNNER: 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26',
    COLLECTOR: '9881811dad18c5d2b005702a32fe5ff59eea1977fe41bea1bdc7cedc6576c329',
    ORIGINAL_IO: '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377',
    OLD_PLAN: '1442e92367826a06154fca9debc8b5c8aff357ad749421c1ea7cfeb755058e87',
    INDEX: '26b9b6b84f51714a6e045a2417decf5ee35b90c9b6cadfdd2683f26e60ec348d',
}
PLAN = HERE / 'plan.json'
BATCH_CLAIM = HERE / 'batch-execution-claim.json'
THREAD_ENV = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def ref(path):
    path = Path(path).absolute()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest.hexdigest())


def read(identity):
    assert ref(identity['path']) == identity, identity['path']
    return json.loads(Path(identity['path']).read_bytes())


def write(path, value):
    path = Path(path)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return ref(path)


def verify_runtime():
    assert Path(sys.executable).absolute() == PYTHON and sys.flags.optimize == 0
    assert HERE.is_relative_to(BASE)
    assert not any(path.is_symlink() for path in (HERE, *HERE.parents))


def load_runner():
    assert ref(RUNNER)['sha256'] == PINS[RUNNER]
    assert ref(ORIGINAL_IO)['sha256'] == PINS[ORIGINAL_IO]
    sys.path.insert(0, str(T))
    spec = importlib.util.spec_from_file_location('remaining19_frozen_runner', RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prior_activity(sequence, roots, excluded=()):
    """Find any attempt/dispatch/claim for this five-scope lineage, not other tasks."""
    excluded = {Path(path).absolute() for path in excluded}
    found = set()
    direct_names = ('sequence'+sequence, 'sequence'+sequence+'-dispatch.json',
                    'sequence'+sequence+'.stdout.log', 'sequence'+sequence+'-claim.json')
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for parent, dirs, files in os.walk(root, followlinks=False):
            parent = Path(parent)
            for name in (*dirs, *files):
                path = parent/name
                if name in direct_names and path.absolute() not in excluded:
                    found.add(str(path))
            for name in files:
                if name not in ('attempt-start.json','execution-claim.json','sequence-claim.json') and not name.endswith('-dispatch.json'):
                    continue
                path = parent/name
                if path.absolute() in excluded:
                    continue
                # A malformed claim cannot be treated as absent.
                try:
                    record = json.loads(path.read_bytes())
                except (OSError, ValueError) as error:
                    raise AssertionError(('unreadable prior attempt record', str(path))) from error
                if record.get('sequence_id', record.get('sequence')) == sequence:
                    found.add(str(path))
    return sorted(found)


def assert_unstarted(sequence):
    roots = (T, P/'interruption-resolution-20261029T2046/0056', HERE)
    evidence = prior_activity(sequence, roots)
    assert not evidence, ('existing five-scope attempt/dispatch/claim', sequence, evidence)


def source_contract():
    identities = {str(path): ref(path) for path in PINS}
    for path, sha in PINS.items():
        assert identities[str(path)]['sha256'] == sha, path
    old = read(identities[str(OLD_PLAN)])
    index = read(identities[str(INDEX)])
    manifest = read(old['manifest'])
    assert index['completed_five_scope_sequences'] == len(index['completed']) == 27
    assert index['five_scope_events'] == 3532
    assert not index['active'] and not index['full46_teacher_admitted'] and not index['priority_training_admitted']
    done = set()
    for item in index['completed']:
        assert item['sequence_id'] not in done and item['observed_qualified_five_scopes']
        receipt = read(item['receipt'])
        assert receipt['sequence_id'] == item['sequence_id'] and not receipt['full46_teacher_admitted']
        done.add(item['sequence_id'])
    assert '0056' in done and '0087' in done
    rows = {row['sequence_id']: row for row in manifest['rows']}
    assert len(rows) == 46 and len(done) == 27
    selected = [row for row in old['sequences'] if row['sequence_id'] not in done]
    assert tuple(row['sequence_id'] for row in selected) == SEQUENCES
    assert set(index['remaining_five_scope_sequence_ids']) == set(SEQUENCES) == set(rows)-done
    for row in selected:
        original = rows[row['sequence_id']]
        database = next(value for value in original['storage']['members'] if value['path'].endswith('.sqlite'))
        assert row['source_task'] == original['source_task']
        assert row['archive_sha256'] == original['archive_sha256']
        assert row['database_bytes'] == database['bytes']
    assert old['stage_order'] == ['runtime_raw_cache203_context','structure','causal','fresh_state','action']
    assert old['original_semantic_ATOL_RTOL'] == [1e-8,1e-8]
    return identities, old, index, selected


def prepare():
    verify_runtime()
    assert not PLAN.exists() and not BATCH_CLAIM.exists()
    identities, old, index, selected = source_contract()
    for row in selected:
        assert_unstarted(row['sequence_id'])
    runner = load_runner()
    # Original read-only admission only; no model or numerical verifier is called.
    resources = runner.original.resource_admission(HERE/('sequence'+SEQUENCES[0]), selected[0]['database_bytes'])
    assert resources['external_free_bytes'] > sum(row['database_bytes'] for row in selected)+20*1024**3
    value = dict(kind='teacher3407_remaining19_first_five_scope_supervision_v1', at=now(),
        supervisor=ref(__file__), source_pins=identities, original_plan=identities[str(OLD_PLAN)],
        qualified27_index=identities[str(INDEX)], prior_completed=index['completed'],
        runner=identities[str(RUNNER)], collector=identities[str(COLLECTOR)], manifest=old['manifest'],
        original_IO_entry=identities[str(ORIGINAL_IO)], sequences=selected,
        stage_order=old['stage_order'], original_semantic_ATOL_RTOL=[1e-8,1e-8],
        resource_admission=resources, original_thread_environment={key:os.environ.get(key) for key in THREAD_ENV},
        authorization='Direct human complete A-K goal; first never-started missing-five checks only. Not a failed-attempt retry.',
        parallel_numeric_children=1, output_root=str(HERE), frozen_numeric_functions_changed=False,
        GPU_mask_set=False, resource_limits_added=False, target_trajectory_or_factors_rerun=False,
        remote_operations=False, source_deletion=False, automatic_retry=False,
        full46_teacher_admitted=False, priority_training_admitted=False)
    identity = write(PLAN, value)
    return dict(plan=identity, numerical_execution_started=False)


def load_plan(expected_sha):
    verify_runtime()
    identity = ref(PLAN); assert identity['sha256'] == expected_sha
    plan = read(identity)
    assert plan['supervisor'] == ref(__file__) and plan['output_root'] == str(HERE)
    assert tuple(row['sequence_id'] for row in plan['sequences']) == SEQUENCES
    for value in plan['source_pins'].values():
        assert ref(value['path']) == value
    assert plan['original_thread_environment'] == {key:os.environ.get(key) for key in THREAD_ENV}
    return identity, plan


def launch(expected_sha):
    identity, plan = load_plan(expected_sha)
    assert not BATCH_CLAIM.exists()
    for row in plan['sequences']:
        assert_unstarted(row['sequence_id'])
    runner = load_runner()
    resources = runner.original.resource_admission(HERE/('sequence'+SEQUENCES[0]), plan['sequences'][0]['database_bytes'])
    assert resources['external_free_bytes'] > sum(row['database_bytes'] for row in plan['sequences'])+20*1024**3
    claim = write(BATCH_CLAIM, dict(at=now(), plan=identity, supervisor=ref(__file__),
        launcher_PID=os.getpid(), one_batch_launch_only=True, automatic_retry=False))
    write(HERE/'supervisor-start.json', dict(at=now(), plan=identity, claim=claim,
        resources=resources, supervisor=ref(__file__), detached=True))
    command = [str(PYTHON),'-B',str(Path(__file__).absolute()),'--supervise','--plan-sha256',expected_sha]
    try:
        with (HERE/'supervisor.stdout-stderr.log').open('xb') as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        value = dict(at=now(), supervisor_PID=child.pid, command=command, plan=identity,
            claim=claim, output=str(HERE), automatic_retry=False)
        write(HERE/'launch.json',value)
        return value
    except BaseException as error:
        write(HERE/'launch-failure.json',dict(at=now(), error=repr(error),
            traceback=traceback.format_exc(), automatic_retry=False))
        raise


def wait_child(command, log_path, entry, on_started=None):
    started, wall = now(), time.monotonic()
    with Path(log_path).open('xb') as stream:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        if on_started:
            on_started(child.pid, started)
        waited, status, usage = os.wait4(child.pid, 0)
        assert waited == child.pid
        child.returncode = os.waitstatus_to_exitcode(status)
        stream.flush(); os.fsync(stream.fileno())
    return dict(started=started, finished=now(), pid=child.pid, entry=entry,
        child_command=command, separate_session=True, exit_code=child.returncode,
        signal=-child.returncode if child.returncode < 0 else None, wait_status=status,
        wall_seconds=time.monotonic()-wall, CPU_user_seconds=usage.ru_utime,
        CPU_system_seconds=usage.ru_stime, CPU_seconds=usage.ru_utime+usage.ru_stime,
        stdout=ref(log_path), automatic_retry=False)


def verify_frozen_entries(plan):
    """Recheck actual launch bytes, not only the earlier batch admission."""
    assert ref(RUNNER) == plan['runner']
    assert ref(COLLECTOR) == plan['collector']
    assert ref(ORIGINAL_IO) == plan['original_IO_entry']


def validate_collected_receipt(receipt, row, plan, out, terminal_identity):
    assert receipt['sequence_id'] == row['sequence_id'] and receipt['all_five_numeric_checks_completed_and_read_back']
    assert receipt['original_semantic_ATOL_RTOL'] == [1e-8,1e-8]
    assert receipt['original_source_task'] == row['source_task']
    assert receipt['original_archive']['sha256'] == row['archive_sha256']
    assert receipt['entry'] == plan['runner']
    assert receipt['original_IO_entry'] == plan['original_IO_entry']
    assert receipt['collector'] == plan['collector']
    assert receipt['completion'] == ref(out/'completion.json')
    assert receipt['process_exit'] == terminal_identity == ref(out/'process-exit.json')
    read(receipt['completion']); read(receipt['process_exit'])
    assert not receipt['full46_teacher_admitted'] and not receipt['priority_training_admitted']


def execute_unit(row, identity, plan, runner):
    sequence = row['sequence_id']; out = HERE/('sequence'+sequence)
    assert_unstarted(sequence)
    verify_frozen_entries(plan)
    resources = runner.original.resource_admission(out, row['database_bytes'])
    claim = write(HERE/('sequence'+sequence+'-claim.json'), dict(at=now(),
        sequence_id=sequence, plan=identity, output=str(out), entry=plan['runner'],
        first_attempt_only=True, automatic_retry=False))
    def started(pid, at):
        write(HERE/('sequence'+sequence+'-dispatch.json'), dict(started=at, sequence_id=sequence,
            seed=3407, PID=pid, output=str(out), entry=plan['runner'], claim=claim,
            resource_admission=resources, supervisor_PID=os.getpid(), automatic_retry=False))
    verify_frozen_entries(plan)
    terminal = wait_child([str(PYTHON),'-B','-u',str(RUNNER),'--sequence',sequence,'--output',str(out)],
        HERE/('sequence'+sequence+'.stdout.log'), plan['runner'], started)
    terminal_path = out/'process-exit.json' if out.is_dir() else HERE/('sequence'+sequence+'-admission-exit.json')
    terminal_identity = write(terminal_path, terminal)
    if terminal['exit_code'] != 0:
        return dict(sequence_id=sequence, state='numeric_or_admission_failed_preserved',
            terminal=terminal_identity, automatic_retry=False)
    # A successful child alone is insufficient; the frozen collector must pass.
    collector_command = [str(PYTHON),'-B',str(COLLECTOR),'--output',str(out)]
    def collector_started(pid, at):
        write(HERE/('sequence'+sequence+'-collection-dispatch.json'), dict(started=at,
            sequence_id=sequence, PID=pid, output=str(out), entry=plan['collector'],
            command=collector_command, supervisor_PID=os.getpid(), automatic_retry=False))
    verify_frozen_entries(plan)
    collection = wait_child(collector_command,
        HERE/('sequence'+sequence+'-collection.stdout.log'), plan['collector'],collector_started)
    collection_identity = write(HERE/('sequence'+sequence+'-collection-exit.json'),collection)
    if collection['exit_code'] != 0:
        return dict(sequence_id=sequence, state='collection_failed_preserved',
            terminal=terminal_identity, collection_terminal=collection_identity, automatic_retry=False)
    receipt_identity = ref(out/'complete-five-scope-readback.json'); receipt = read(receipt_identity)
    verify_frozen_entries(plan)
    validate_collected_receipt(receipt,row,plan,out,terminal_identity)
    return dict(sequence_id=sequence,state='collected_original_five_scopes',receipt=receipt_identity,
        terminal=terminal_identity,collection_terminal=collection_identity,events=receipt['events'],
        wall_seconds=receipt['measured']['wall_seconds'],CPU_seconds=receipt['measured']['CPU_seconds'])


def run_serial(rows, execute):
    """Fail closed: never dispatch the next sequence after either child fails."""
    completed = []
    for row in rows:
        item = execute(row)
        if item['state'] != 'collected_original_five_scopes':
            return completed, item
        completed.append(item)
    return completed, None


def supervise(expected_sha):
    identity, plan = load_plan(expected_sha)
    claim = read(ref(BATCH_CLAIM)); start = read(ref(HERE/'supervisor-start.json'))
    assert claim['plan'] == start['plan'] == identity
    assert claim['supervisor'] == start['supervisor'] == ref(__file__)
    assert start['claim'] == ref(BATCH_CLAIM) and claim['one_batch_launch_only']
    write(HERE/'supervisor-running.json',dict(at=now(),PID=os.getpid(),plan=identity,
        claim=ref(BATCH_CLAIM),automatic_retry=False))
    started = now()
    try:
        runner = load_runner()
        def execute(row):
            item = execute_unit(row, identity, plan, runner)
            write(HERE/('sequence'+row['sequence_id']+'-supervision-result.json'),item)
            print(json.dumps(item,ensure_ascii=False),flush=True)
            return item
        completed, failed = run_serial(plan['sequences'], execute)
        if failed:
            write(HERE/'failed-preserved.json',dict(at=now(),plan=identity,failed=failed,
                completed=completed,remaining_not_started=[r['sequence_id'] for r in plan['sequences']
                    if r['sequence_id'] not in {v['sequence_id'] for v in completed} and r['sequence_id']!=failed['sequence_id']],
                automatic_retry=False))
        else:
            assert len(completed) == 19
            write(HERE/'batch-completion.json',dict(started=started,finished=now(),plan=identity,
                completed=completed,first_numerical_attempts=19,complete_five_scope_readbacks=19,
                prior_qualified_five_scope_sequences=27,original_five_scope_coverage_with_prior=46,
                target_trajectory_factor_joined=False,full46_teacher_admitted=False,
                priority_training_admitted=False,automatic_retry=False))
        write(HERE/'supervisor-terminal.json',dict(at=now(),PID=os.getpid(),plan=identity,
            successful_units=len(completed),failed_unit=failed,exit_code=1 if failed else 0,
            full46_teacher_admitted=False,automatic_retry=False))
        return 1 if failed else 0
    except BaseException as error:
        write(HERE/'supervisor-failure.json',dict(at=now(),PID=os.getpid(),plan=identity,
            error=repr(error),traceback=traceback.format_exc(),automatic_retry=False,
            child_may_still_be_running=True,live_observation_required=True))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true');mode.add_argument('--launch',action='store_true')
    mode.add_argument('--supervise',action='store_true');parser.add_argument('--plan-sha256')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(),ensure_ascii=False))
    else:
        assert args.plan_sha256
        if args.launch:
            print(json.dumps(launch(args.plan_sha256),ensure_ascii=False))
        else:
            sys.exit(supervise(args.plan_sha256))
