"""Wait for the existing task, then run its authorized collection and checks once.

No task submission, mutation, restart, numerical retry, or scheduled automation.
"""
from pathlib import Path
import datetime, hashlib, json, os, subprocess, sys, time, traceback

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE / 'V2V-unit4-authorized-complete-pipeline-20261027T1755'
TASK_ID = 'b71c2e8c7e6b49019936768ac07d452d'
BOOTSTRAP = '5811a1d506b11beefbaecca7a6227a59f2a83fe1febae9999a8a5ab06dbc31d6'
PINS = {
    'direct-human-full-unit4-once-authorization.json': 'f58db29a2c383621f54788f3aac604901dcc57346fd751f9551e60fc2fa37fd3',
    'collect_complete_unit4_candidate.py': 'f7b174bc4bc4226402ff536ff9506b6f1c4ed1058fd54c14c79f794075c4423e',
    'run_complete_unit4_six_checks.py': 'bf8e37c946f636b4d4cfa7903f340c0ef1338a9ea0ccbb0745ff099314010783',
    'collect_unit4_six_checks.py': 'db398ee7490f6b0649c5931066072e330759e971f5420e1d0d6db37f56b4ae79',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat()

def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def bindings():
    assert not sys.flags.optimize and sys.platform == 'darwin'
    for name, digest in PINS.items():
        assert sha(P / name) == digest, name
    auth = json.loads((P / 'direct-human-full-unit4-once-authorization.json').read_bytes())
    assert auth['approved'] is True and auth['execution_count'] == 1
    assert auth['scope'] == 'V2V_unit4_complete180_output_prefilter_retry_once'
    assert auth['direct_human_reply'] and auth['bootstrap_sha256'] == BOOTSTRAP
    assert auth['independent_pipeline_sha256'] == PINS['run_complete_unit4_six_checks.py']
    submission = json.loads((P / 'full-unit4-retry-submission.json').read_bytes())
    assert submission['task_id'] == TASK_ID and submission['source_sha256'] == BOOTSTRAP

def run(name, args):
    bindings()
    start = time.monotonic()
    with (OUT / (name + '.log')).open('x') as log:
        child = subprocess.Popen([sys.executable, '-u', *map(str, args)], stdout=log, stderr=subprocess.STDOUT)
        save(OUT / (name + '-started.json'), {'at': now(), 'PID': child.pid, 'argv': args_as_text(args)})
        while True:
            try:
                code = child.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(json.dumps({'at': now(), 'stage': name, 'PID': child.pid,
                                  'wall_seconds': time.monotonic() - start}), flush=True)
    save(OUT / (name + '-observed-exit.json'), {'at': now(), 'observed_exit_code': code,
                                             'wall_seconds': time.monotonic() - start})
    assert code == 0, name + ' failed; outputs retained, no retry'
    return code

def args_as_text(args):
    return [str(x) for x in args]

def main():
    from clearml import Task
    bindings()
    assert not OUT.exists() and not any(x.is_symlink() for x in [OUT, *OUT.parents])
    claim = P / 'complete-unit4-authorized-pipeline.once.json'
    save(claim, {'at': now(), 'PID': os.getpid(), 'task_id': TASK_ID,
                 'entry_sha256': sha(__file__), 'output': str(OUT),
                 'authority_sha256': PINS['direct-human-full-unit4-once-authorization.json'],
                 'new_task_submission': False, 'automatic_retry': False})
    OUT.mkdir()
    failure = None
    try:
        while True:
            bindings()
            try:
                task = Task.get_task(task_id=TASK_ID)
                task.reload()
            except Exception as error:
                # Retry only a read-only status observation, never an experiment or child step.
                print(json.dumps({'at': now(), 'phase': 'read_only_observation_unavailable',
                                  'exception_type': type(error).__name__, 'task_modified': False}), flush=True)
                time.sleep(60)
                continue
            assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == BOOTSTRAP
            status = str(task.status)
            print(json.dumps({'at': now(), 'phase': 'waiting_existing_task',
                              'task_id': TASK_ID, 'status': status}), flush=True)
            if status in ('completed', 'failed', 'stopped'):
                break
            time.sleep(60)
        save(OUT / 'production-terminal-observed.json', {'at': now(), 'task_id': TASK_ID, 'status': status})
        collected = OUT / 'collection'
        run('registered-artifact-collection', [P / 'collect_complete_unit4_candidate.py', '--output', collected])
        assert status == 'completed', 'Unsuccessful production preserved; no numerical execution or retry'
        evidence = json.loads((collected / 'candidate-production-readback-and-prefix-assessment.json').read_bytes())
        assert evidence['registered_and_all_replay_member_full_SHA_reread'] is True
        assert evidence['original_committed_prediction_prefix_byte_exact'] is True
        assert evidence['complete_production_events'] == 180 and evidence['original_work_cap'] == 65536
        code = run('six-independent-checks', [P / 'run_complete_unit4_six_checks.py', '--collected', collected,
                                            '--authorization', P / 'direct-human-full-unit4-once-authorization.json'])
        run('terminal-full-SHA-readback', [P / 'collect_unit4_six_checks.py', '--collected', collected,
                                         '--observed-supervisor-exit-code', str(code)])
        proof = collected / 'independent-output-prefilter/unit4-six-checks-terminal-full-readback.json'
        result = json.loads(proof.read_bytes())
        assert result['complete_unit4_six_independent_checks_passed'] is True
        save(OUT / 'authorized-unit4-complete.json', {'at': now(), 'task_id': TASK_ID,
             'final_receipt': str(proof), 'sha256': sha(proof), 'full81_accepted': False, 'full_A_K_complete': False})
    except BaseException:
        failure = traceback.format_exc()
        save(OUT / 'pipeline-failure.json', {'at': now(), 'traceback': failure, 'automatic_retry': False,
                                            'outputs_preserved': True, 'teacher_modified': False})
        raise
    finally:
        save(OUT / 'pipeline-terminal.json', {'at': now(), 'failure': failure, 'teacher_modified': False,
                                             'automatic_retry': False, 'source_deleted': False})

if __name__ == '__main__':
    main()
