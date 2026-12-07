"""Wait for the existing task, then run its authorized collection and checks once.

No task submission, mutation, restart, numerical retry, or scheduled automation.
"""
from pathlib import Path
import datetime, hashlib, json, os, subprocess, sys, time, traceback

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = None

NUMERIC_PY = BASE / 'V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
TASK_ID = None
BOOTSTRAP = '2514a096a2a7f62f3e6f8d20be787fa72ce5ef60ffd029693cd0e24833a0d03e'
PINS = {'unit5-source-bound-execution-contract.json': '71d46058593094ef3b512b06fc85dcf12ca41d26972534d062240bcfab6fb2f0', 'collect_complete_unit5_candidate.py': '9ae62f5d7e3bd915f2dcbaf14d778eb7941f3984cce116e7832b796e9d4317ac', 'run_complete_unit5_six_checks.py': '9fdb9121c3f27c4623aa8eceeb979983b437d0895d5964e3daddf367dfefa012', 'collect_unit5_six_checks.py': 'c77ee705ddbe443d4d44a0569586e0ad9d1721a977917b4d2b2eda97bd4fe177'}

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

def bindings(require_submission=True):
    assert not sys.flags.optimize and sys.platform == 'darwin'
    for name, digest in PINS.items():
        assert sha(P / name) == digest, name
    contract = json.loads((P / 'unit5-source-bound-execution-contract.json').read_bytes())
    assert contract['unit_index'] == 5 and contract['events'] == 310 and contract['factor_rows'] == 39484
    assert contract['first_attempt_only'] and not contract['unit4_retry_authority_reused']
    assert contract['bootstrap_sha256'] == BOOTSTRAP
    assert contract['independent_pipeline_sha256'] == PINS['run_complete_unit5_six_checks.py']
    if require_submission:
        submission = json.loads((P / 'unit5-submission.json').read_bytes())
        assert submission['unit_index'] == 5 and submission['source_sha256'] == BOOTSTRAP
        assert submission['task_id'] == TASK_ID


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
    import argparse
    global OUT, TASK_ID
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--output',type=Path)
    a=ap.parse_args()
    bindings(False)
    runtime=qualified_numeric_runtime()
    if a.preflight_only:
        print(json.dumps({'sources_passed':True,'qualified_runtime':runtime,'task_contacted':False,'numeric_started':False}));return
    assert a.output and a.output.is_absolute() and a.output.is_relative_to(BASE)
    OUT=a.output
    TASK_ID=json.loads((P/'unit5-submission.json').read_bytes())['task_id']
    bindings()
    assert not OUT.exists() and not any(x.is_symlink() for x in [OUT, *OUT.parents])
    claim = P / 'complete-unit5-authorized-pipeline-runtime-route.once.json'
    runtime = qualified_numeric_runtime()
    save(claim, {'at': now(), 'PID': os.getpid(), 'task_id': TASK_ID,
                 'entry_sha256': sha(__file__), 'output': str(OUT),
                 'source_contract_sha256': PINS['unit5-source-bound-execution-contract.json'],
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
        run('registered-artifact-collection', [P / 'collect_complete_unit5_candidate.py', '--output', collected])
        assert status == 'completed', 'Unsuccessful production preserved; no numerical execution or retry'
        evidence = json.loads((collected / 'candidate-production-readback-assessment.json').read_bytes())
        assert evidence['registered_and_all_replay_member_full_SHA_reread'] is True
        assert evidence['complete_production_events'] == 310 and evidence['original_work_cap'] == 65536
        code = run('six-independent-checks', [P / 'run_complete_unit5_six_checks.py', '--collected', collected,
                                            '--execution-contract', P / 'unit5-source-bound-execution-contract.json'])
        run('terminal-full-SHA-readback', [P / 'collect_unit5_six_checks.py', '--collected', collected,
                                         '--observed-supervisor-exit-code', str(code)])
        proof = collected / 'independent-output-prefilter/unit5-six-checks-terminal-full-readback.json'
        result = json.loads(proof.read_bytes())
        assert result['complete_unit5_six_independent_checks_passed'] is True
        save(OUT / 'authorized-unit5-complete.json', {'at': now(), 'task_id': TASK_ID,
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
