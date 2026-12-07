"""0056 only: separately authorized fresh-state/action retry, original oracles.

The three earlier reports retain their original paths and attempt identity.
No checkpoint, model execution, remote operation, or new resource cap is used.
"""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import validate_preserved_scopes as preserved

PRESERVED_SHA = '671adfed74eb2ff18f153ba4905cf7111997ff617c05b1b2589fc1ea15ee7257'
SCOPES = ('fresh_state', 'action')
OUTPUT = HERE / 'authorized-attempt'
PYTHON = Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python')
ACTION = 'teacher3407_0056_original_remaining_two_retry_once'


def ref(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': preserved.sha(path)}


def read(record):
    assert ref(record['path']) == record
    return json.loads(Path(record['path']).read_bytes())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def now():
    import datetime
    return datetime.datetime.now().astimezone().isoformat()


def load_release(digest):
    release_ref = ref(HERE / 'release.json')
    assert release_ref['sha256'] == digest
    release = read(release_ref)
    assert release['action'] == ACTION and release['new_scopes'] == list(SCOPES)
    assert release['events'] == 188 and release['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert release['output'] == str(OUTPUT) and release['python'] == str(PYTHON)
    assert release['automatic_retry'] is False and release['partial_checkpoint_resume'] is False
    assert release['files'] and len({r['path'] for r in release['files']}) == len(release['files'])
    for record in release['files']:
        assert ref(record['path']) == record
    assert ref(__file__) in release['files'] and ref(preserved.__file__) in release['files']
    assert ref(HERE / 'supervise_remaining_two_once.py') in release['files']
    assert ref(preserved.__file__)['sha256'] == PRESERVED_SHA
    return release_ref


def validate_authorization(value, release_sha):
    assert value['action'] == ACTION and value['release_sha256'] == release_sha
    assert value['approved'] is True and value['attempt_limit'] == 1
    assert value['human_authorization']['answer'].strip()
    assert value['human_authorization']['message_or_question_id'].strip()
    assert value['sequence_id'] == '0056' and value['events'] == 188
    assert value['scopes'] == list(SCOPES)
    assert value['semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert value['publish_or_transfer'] is False and value['modify_remote_tasks'] is False


def active_contract():
    assert sys.flags.optimize == 0 and 'torch' not in sys.modules
    assert Path(sys.executable).absolute() == PYTHON
    assert ref(preserved.__file__)['sha256'] == PRESERVED_SHA
    context, values, reports, proof = preserved.validate()
    runner = sys.modules['run_remaining_five_scope_sequence_once']
    review = json.loads((HERE.parent / 'completed-scope-preservation-review.json').read_bytes())
    database = ref(review['original_database_full_bytes_reread']['path'])
    assert database['bytes'] == context['sequence']['database']['bytes']
    assert database['sha256'] == context['sequence']['database']['sha256']
    old_source = read(ref(Path(database['path']).parent / 'source-readback.json'))
    assert old_source['archive'] == context['archive'] and old_source['database'] == database
    assert old_source['members'] == {r['path']: r for r in context['row']['storage']['members']}
    assert old_source['original_metadata_and_all_database_bytes_unchanged'] is True
    old_attempt = read(ref(Path(database['path']).parent / 'attempt-start.json'))
    inherited = old_attempt['resource_admission']['inherited_environment']
    assert {k: os.environ.get(k) for k in inherited} == inherited, 'Original thread environment changed'
    return runner, context, values, reports, proof, database


def admit_cache_and_load(runner, context):
    e, sources = runner.original, context['sources']
    sys.path.insert(0, str(Path(sources['runtime_raw_cache203_context']['path']).parent))
    cache = e.load('original_five_scope_final_cache', sources['runtime_raw_cache203_context'])
    e.load('teacher_structure', sources['structure'])
    modules = {
        'structure': e.load('versioned_shared_schema_structure', sources['versioned_structure']),
        'causal': e.load('original_five_scope_causal', sources['causal']),
        'fresh_state': e.load('original_five_scope_fresh', sources['fresh_state']),
        'action': e.load('original_five_scope_action', sources['action']),
    }
    admission = cache.CacheAdmission(3407, Path(context['checkpoint']['path']))
    assert admission.binding == context['cache']['cache_constructor_binding']
    members = {}
    for key, frame_record in admission.frames.items():
        if key[0] == '0056':
            for role in ('metadata', 'arrays'):
                item = frame_record['manifest_entry'][role]; relative = Path(item['path'])
                assert not relative.is_absolute() and '..' not in relative.parts
                record = e.ref(admission.root / relative)
                assert record['bytes'] == item['bytes'] and record['sha256'] == item['sha256']
                members[record['path']] = record
    assert members
    import numpy as np
    evidence = dict(binding=admission.binding, raw_sequence_members=list(members.values()),
        raw_member_count=len(members), raw_member_bytes=sum(r['bytes'] for r in members.values()),
        all_sequence_cache_member_bytes_read_back=True, original_frame_per_read_SHA_checks_retained=True,
        original_constructor_inputs=context['cache']['constructor_read_files'],
        python=sys.version, executable=sys.executable, numpy_version=np.__version__,
        numpy_config=np.__config__.show(mode='dicts'))
    return modules, evidence


def validate_cache(record, context, original_cache):
    assert record['binding'] == context['cache']['cache_constructor_binding']
    for flag in ('all_sequence_cache_member_bytes_read_back', 'original_frame_per_read_SHA_checks_retained'):
        assert record[flag] is True
    assert record['original_constructor_inputs'] == context['cache']['constructor_read_files']
    rows = record['raw_sequence_members']
    assert rows == original_cache['raw_sequence_members']
    assert rows and len(rows) == len({r['path'] for r in rows}) == record['raw_member_count']
    assert sum(r['bytes'] for r in rows) == record['raw_member_bytes']
    for row in rows + record['original_constructor_inputs']:
        assert ref(row['path']) == row
    # Preserve the actual original numerical environment, not just its name.
    for field in ('python', 'executable', 'numpy_version', 'numpy_config'):
        assert record[field] == original_cache[field], field


def execute(out, release_sha):
    assert out == OUTPUT
    start_ref = ref(out / 'supervisor-start.json'); start = read(start_ref)
    release = load_release(release_sha)
    assert start['release'] == release and start['output'] == str(out)
    authorization = read(start['authorization'])
    validate_authorization(authorization, release_sha)
    consumed = read(ref(HERE / 'attempt-consumed.json'))
    assert consumed['release'] == release and consumed['authorization'] == start['authorization']
    assert consumed['output'] == str(out)
    write(out / 'execution-claim.json', dict(at=now(), PID=os.getpid(), release=release,
        authorization=start['authorization'], output=str(out), attempt_limit=1))
    wall, cpu, started, stage = time.monotonic(), time.process_time(), now(), 'source_readback'
    native = (out / 'native-failure-stacks.txt').open('x')
    faulthandler.enable(native)
    def progress(value):
        record = dict(at=now(), sequence_id='0056', stage=stage,
            wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu, progress=value)
        with (out / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush(); os.fsync(stream.fileno())
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)
    try:
        runner, context, values, reports, proof, database = active_contract()
        # Preserve original admission thresholds; out already belongs to the supervisor.
        resources = runner.original.resource_admission(out / 'resource-check-placeholder', database['bytes'])
        write(out / 'attempt-start.json', dict(started=started, pid=os.getpid(), release=release,
            source_task=context['sequence']['source_task'], selected_sequence=context['sequence'],
            sources=context['sources'], database=database, archive=context['archive'],
            new_scopes=list(SCOPES), reused_reports=reports, reuse_proof=proof,
            resource_admission=resources, original_scope_headers_unchanged=True,
            partial_checkpoint_resume=False, numerical_tolerances=[1e-8, 1e-8]))
        modules, cache = admit_cache_and_load(runner, context)
        original_cache = read(ref(Path(database['path']).parent / 'cache-environment-readback.json'))
        validate_cache(cache, context, original_cache)
        write(out / 'cache-environment-readback.json', cache)
        numeric_started = now(); stages = {}
        for stage in SCOPES:
            sw, sc, ss = time.monotonic(), time.process_time(), now()
            progress({'event': 'scope_begin'})
            value = modules[stage].verify_database(Path(database['path']), database['sha256'], progress)
            write(out / (stage + '.json'), value); values[stage] = value
            stages[stage] = dict(started=ss, finished=now(), wall_seconds=time.monotonic()-sw,
                CPU_seconds=time.process_time()-sc, report=ref(out / (stage + '.json')))
            progress({'event': 'scope_end', 'report': stages[stage]})
        runner.validate(values, context)
        assert ref(database['path']) == database and 'torch' not in sys.modules
        for source in context['sources'].values():
            assert ref(source['path']) == source
        for report in reports.values():
            read(report)
        write(out / 'completion.json', dict(kind=ACTION, started=started, numerical_started=numeric_started,
            finished=now(), wall_seconds=time.monotonic()-wall, CPU_seconds=time.process_time()-cpu,
            sequence_id='0056', events=188, observations=context['expected_observations'],
            release=release, supervisor_start=start_ref, attempt_start=ref(out / 'attempt-start.json'),
            database=database, original_archive=context['archive'], sources=context['sources'],
            original_source_task=context['sequence']['source_task'],
            reused_original_reports=reports, executed_scopes=list(SCOPES), stages=stages,
            cache_readback=ref(out / 'cache-environment-readback.json'), progress=ref(out / 'progress.jsonl'),
            all_five_report_values_passed=True, cross_attempt_report_join=True,
            original_scope_headers_unchanged=True, automatic_retry=False, partial_checkpoint_resume=False,
            target_trajectory_factor_joined=False, full46_teacher_admitted=False, final_collection_required=True))
    except BaseException as error:
        write(out / 'failure.json', dict(at=now(), stage=stage, error=type(error).__name__,
            message=str(error), traceback=traceback.format_exc(), wall_seconds=time.monotonic()-wall,
            CPU_seconds=time.process_time()-cpu, automatic_retry=False))
        raise
    finally:
        faulthandler.disable(); native.close()


def validate_progress(rows, stages):
    order = []
    for row in rows:
        assert row['sequence_id'] == '0056' and row['stage'] in SCOPES
        assert row['wall_seconds'] >= 0 and row['CPU_seconds'] >= 0
        event = row['progress'].get('event')
        if event in ('scope_begin', 'scope_end'):
            order.append((row['stage'], event))
            if event == 'scope_end':
                assert row['progress']['report'] == stages[row['stage']]
    assert order == [(scope, event) for scope in SCOPES for event in ('scope_begin', 'scope_end')]


def collect(out, release_sha):
    assert out == OUTPUT
    expected_files = ('supervisor-start.json', 'launch.json', 'supervisor-running.json',
        'child-start.json', 'numeric.stdout-stderr.log', 'supervisor.stdout-stderr.log',
        'attempt-start.json', 'native-failure-stacks.txt', 'cache-environment-readback.json',
        'progress.jsonl', 'fresh_state.json', 'action.json', 'completion.json',
        'process-exit.json', 'supervisor-terminal.json', 'execution-claim.json')
    assert {p.name for p in out.iterdir()} == set(expected_files), 'Missing terminal or unexpected failure/file'
    release = load_release(release_sha)
    runner, context, values, reports, proof, database = active_contract()
    consumed = read(ref(HERE / 'attempt-consumed.json'))
    assert consumed['release'] == release and consumed['output'] == str(out)
    assert consumed['attempt_limit'] == 1 and consumed['automatic_retry'] is False
    launch = read(ref(out / 'launch.json')); running = read(ref(out / 'supervisor-running.json'))
    child_start = read(ref(out / 'child-start.json')); supervisor_terminal = read(ref(out / 'supervisor-terminal.json'))
    supervisor_PID = launch['supervisor_PID']
    assert running['PID'] == child_start['supervisor_PID'] == supervisor_terminal['PID'] == supervisor_PID
    supervisor_command = [str(PYTHON), '-B', str(HERE / 'supervise_remaining_two_once.py'),
        '--supervise', '--release-sha256', release_sha]
    assert launch['command'] == supervisor_command
    live = subprocess.run(['ps', '-p', str(supervisor_PID), '-o', 'command='], capture_output=True, text=True)
    assert live.returncode in (0, 1)
    assert not ('supervise_remaining_two_once.py' in live.stdout and '--supervise' in live.stdout), 'Supervisor is still running; collect later'
    for value in (launch, running, supervisor_terminal, child_start):
        assert value['release'] == release
    assert supervisor_terminal['child_exit_code'] == 0 and supervisor_terminal['collection_required'] is True
    assert supervisor_terminal['automatic_retry'] is False
    completed_ref, terminal_ref = ref(out / 'completion.json'), ref(out / 'process-exit.json')
    completed, terminal = read(completed_ref), read(terminal_ref)
    assert terminal['exit_code'] == 0 and terminal['release'] == release
    assert terminal['signal'] is None and terminal['automatic_retry'] is False
    assert terminal['child_PID'] == child_start['child_PID']
    assert terminal['child_entry'] == child_start['child_entry']
    assert terminal['child_command'] == child_start['child_command']
    assert terminal['stdout_stderr'] == ref(out / 'numeric.stdout-stderr.log')
    claim = read(ref(out / 'execution-claim.json'))
    assert claim['PID'] == terminal['child_PID'] and claim['release'] == release
    assert claim['authorization'] == consumed['authorization'] and claim['output'] == str(out)
    assert claim['attempt_limit'] == 1
    assert terminal['child_entry'] == ref(__file__) and terminal['child_command'][0] == str(PYTHON)
    assert terminal['child_command'] == [str(PYTHON), '-B', str(HERE / 'run_remaining_two_once.py'),
        '--execute', '--release-sha256', release_sha]
    assert completed['kind'] == ACTION and completed['release'] == release
    assert completed['events'] == 188 and completed['observations'] == context['expected_observations']
    assert completed['sequence_id'] == '0056' and completed['database'] == database
    assert completed['original_archive'] == context['archive'] and completed['sources'] == context['sources']
    assert completed['original_source_task'] == context['sequence']['source_task']
    assert completed['reused_original_reports'] == reports and completed['executed_scopes'] == list(SCOPES)
    assert tuple(completed['stages']) == SCOPES
    for flag in ('all_five_report_values_passed', 'cross_attempt_report_join', 'original_scope_headers_unchanged'):
        assert completed[flag] is True
    for flag in ('automatic_retry', 'partial_checkpoint_resume', 'target_trajectory_factor_joined', 'full46_teacher_admitted'):
        assert completed[flag] is False
    for field, name in (('attempt_start','attempt-start.json'),('supervisor_start','supervisor-start.json'),
            ('cache_readback','cache-environment-readback.json'),('progress','progress.jsonl')):
        assert completed[field] == ref(out / name)
    start = read(completed['attempt_start']); supervisor = read(completed['supervisor_start'])
    assert supervisor['release'] == release and supervisor['output'] == str(out)
    assert supervisor['authorization'] == consumed['authorization']
    assert supervisor['supervisor'] == ref(HERE / 'supervise_remaining_two_once.py')
    assert supervisor['child_entry'] == ref(__file__)
    assert supervisor['new_scopes'] == list(SCOPES) and supervisor['reused_scopes'] == list(preserved.SCOPES)
    assert supervisor['partial_checkpoint_resume'] is False
    validate_authorization(read(supervisor['authorization']), release_sha)
    assert start['release'] == release and start['pid'] == terminal['child_PID']
    assert start['selected_sequence'] == context['sequence'] and start['reused_reports'] == reports
    assert start['sources'] == context['sources'] and start['database'] == database
    assert start['archive'] == context['archive'] and start['reuse_proof'] == proof
    assert start['new_scopes'] == list(SCOPES) and start['numerical_tolerances'] == [1e-8, 1e-8]
    old_attempt = read(ref(Path(database['path']).parent / 'attempt-start.json'))
    assert start['resource_admission']['inherited_environment'] == old_attempt['resource_admission']['inherited_environment']
    assert start['resource_admission']['limits_applied'] is False
    cache = read(completed['cache_readback'])
    validate_cache(cache, context, read(ref(Path(database['path']).parent / 'cache-environment-readback.json')))
    assert ref(completed['progress']['path']) == completed['progress']
    validate_progress([json.loads(line) for line in Path(completed['progress']['path']).read_text().splitlines()], completed['stages'])
    for stage in SCOPES:
        measured = completed['stages'][stage]
        assert measured['report']['path'] == str(out / (stage + '.json'))
        assert measured['wall_seconds'] >= 0 and measured['CPU_seconds'] >= 0
        values[stage] = read(measured['report'])
    runner.validate(values, context)
    files = [ref(out / name) for name in sorted(expected_files)]
    for record in files:
        assert ref(record['path']) == record, 'Attempt changed while collecting'
    receipt = dict(kind='teacher3407_0056_cross_attempt_five_scope_readback_v1', at=now(),
        sequence_id='0056', events=188, observations=context['expected_observations'],
        original_source_task=context['sequence']['source_task'], database=database, archive=context['archive'],
        reused_original_reports=reports, new_scope_reports={k:v['report'] for k,v in completed['stages'].items()},
        completion=completed_ref, process_exit=terminal_ref, collector=ref(__file__),
        complete_attempt_files=files, consumed_authorization=ref(HERE / 'attempt-consumed.json'),
        all_five_numeric_checks_completed_and_read_back=True, cross_attempt_report_join=True,
        original_semantic_ATOL_RTOL=[1e-8,1e-8], original_scope_headers_unchanged=True,
        target_trajectory_factor_joined=False, full46_teacher_admitted=False,
        priority_training_admitted=False, paper_readiness=False)
    write(out / 'complete-cross-attempt-five-scope-readback.json', receipt)
    return ref(out / 'complete-cross-attempt-five-scope-readback.json')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--execute', action='store_true'); mode.add_argument('--collect', action='store_true')
    ap.add_argument('--release-sha256', required=True); args = ap.parse_args()
    if args.execute:
        execute(OUTPUT, args.release_sha256)
    else:
        print(json.dumps(collect(OUTPUT, args.release_sha256)))
