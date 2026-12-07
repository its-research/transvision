"""Wait for the existing task, then run its authorized collection and checks once.

No task submission, mutation, restart, numerical retry, or scheduled automation.
"""
from pathlib import Path
import datetime, hashlib, json, os, subprocess, sys, time, traceback

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE / 'V2V-unit4-authorized-complete-pipeline-runtime-route-20261027T1843'
PREVIOUS_OUT = BASE / 'V2V-unit4-authorized-complete-pipeline-20261027T1755'
NUMERIC_PY = BASE / 'V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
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


def qualified_numeric_runtime():
    code = "import sys,json,numpy,hashlib;from pathlib import Path;assert numpy.__version__=='1.26.4';p=Path(numpy.__file__).parent/'.dylibs/libopenblas64_.0.dylib';h=hashlib.sha256(p.read_bytes()).hexdigest();assert h=='dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7';print(json.dumps({'python':sys.executable,'NumPy':numpy.__version__,'BLAS_sha256':h,'numeric_execution':False}))"
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        assert os.environ.get(key) == '1'
    result = subprocess.run([str(NUMERIC_PY), '-c', code], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)

def run(name, args):
    bindings()
    start = time.monotonic()
    with (OUT / (name + '.log')).open('x') as log:
        interpreter = NUMERIC_PY if name in ('six-independent-checks', 'terminal-full-SHA-readback') else Path(sys.executable)
        if interpreter == NUMERIC_PY:
            qualified_numeric_runtime()
        child = subprocess.Popen([str(interpreter), '-u', *map(str, args)], stdout=log, stderr=subprocess.STDOUT)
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
    claim = P / 'complete-unit4-authorized-pipeline-runtime-route.once.json'
    handoff = json.loads((P / 'pipeline-runtime-route-handoff.json').read_bytes())
    assert handoff['old_local_waiter_terminated_before_collection_or_numeric'] is True
    assert handoff['remote_task_or_teacher_modified'] is False
    assert handoff['old_entry_sha256'] == 'aaa3ebd022847518cea78962c812475e10a8cfe4b07635e01f2ea65ab7ab5750'
    assert not any((PREVIOUS_OUT / n).exists() for n in ('registered-artifact-collection-started.json', 'six-independent-checks-started.json', 'terminal-full-SHA-readback-started.json'))
    runtime = qualified_numeric_runtime()
    save(claim, {'at': now(), 'PID': os.getpid(), 'task_id': TASK_ID,
                 'entry_sha256': sha(__file__), 'output': str(OUT),
                 'authority_sha256': PINS['direct-human-full-unit4-once-authorization.json'],
                 'new_task_submission': False, 'automatic_retry': False})
    OUT.mkdir()
    save(OUT / 'numeric-runtime-admission.json', runtime)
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
