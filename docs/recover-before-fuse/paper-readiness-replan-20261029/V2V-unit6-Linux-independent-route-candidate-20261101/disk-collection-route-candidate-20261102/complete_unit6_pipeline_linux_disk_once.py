"""Observe existing task terminal once, then collect and check once.

No task submission, mutation, restart, numerical retry, or scheduled automation.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
U=Path(__file__).resolve().parent.parent.parent/'V2V-unit6-held-original-complete-preparation-20261030'
sys.path.insert(0,str(U))
from unit6_release_gate import authority
from pathlib import Path
import datetime, hashlib, json, os, subprocess, sys, time, traceback
P = Path(__file__).resolve().parent.parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = None
NUMERIC_PY = Path(sys.executable)
ROUTE=P/'route-source-pins.json'
ROUTE_SHA='8abfa79cf6b8e09d76acb32312c6c09ca71ea7fcd54b62296666d2603a10535a'
LINUX_PINS={'run_complete_unit6_six_checks_linux.py': '778633e78091148792492c1237fc7417032a700839171092c2071da85061cbc1', 'collect_unit6_six_checks_linux.py': '005642c096fa5e97aba5c8dd9175531c90ce9de5b7498ac55038b28a2baaf1d4'}
TASK_ID = None
BOOTSTRAP = '43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e'
PINS = {'unit6-source-bound-execution-contract.json': '85ffd823f1068b48e45f8905e03ee619e2b0daee80b152ca21f207bdef878c4d', 'collect_complete_unit6_candidate.py': 'f377dd948957bfb17d0280bbb4e51a8073ce1a509396f8f0c6ade07e9d0d9e3c', 'run_complete_unit6_six_checks.py': 'd4786941fc15fcd1f1260957c2ba1e5f90b8f5444665b90322c3c751527c4211', 'collect_unit6_six_checks.py': '6802773c74510a32277ab377b4f6afcf1fc4b6435c85b1331e4a98ec3e5d3575'}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()

def now():
    return datetime.datetime.now().astimezone().isoformat()

def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def bindings(require_submission=True):
    assert not sys.flags.optimize and sys.platform == 'linux'
    for name, digest in PINS.items():
        assert sha(U / name) == digest, name
    contract = json.loads((U / 'unit6-source-bound-execution-contract.json').read_bytes())
    for name, pin in LINUX_PINS.items():
        assert sha(P/name)==pin
    assert sha(ROUTE)==ROUTE_SHA
    assert contract['unit_index'] == 6 and contract['events'] == 304 and (contract['factor_rows'] == 38754)
    assert contract['first_attempt_only'] and (not contract['unit5_failed_or_diagnostic_authority_reused'])
    assert contract['bootstrap_sha256'] == BOOTSTRAP
    assert contract['independent_pipeline_sha256'] == PINS['run_complete_unit6_six_checks.py']
    if require_submission:
        authority()
        submission = json.loads((U / 'unit6-submission.json').read_bytes())
        assert submission['unit_index'] == 6 and submission['source_sha256'] == BOOTSTRAP
        assert submission['task_id'] == TASK_ID

def qualified_numeric_runtime():
    from runtime_readonly import inspect_numpy_blas
    import qualified_query_cache_linux_entry as adapter
    import numpy
    adapter.validate_complete_qualification(ROUTE,ROUTE_SHA)
    return dict(python=sys.executable,NumPy=numpy.__version__,BLAS=inspect_numpy_blas(numpy),resource_settings_changed=False,numeric_execution=False)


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
                print(json.dumps({'at': now(), 'stage': name, 'PID': child.pid, 'wall_seconds': time.monotonic() - start}), flush=True)
    save(OUT / (name + '-observed-exit.json'), {'at': now(), 'observed_exit_code': code, 'wall_seconds': time.monotonic() - start})
    assert code == 0, name + ' failed; outputs retained, no retry'
    return code

def args_as_text(args):
    return [str(x) for x in args]

def main():
    from clearml import Task
    import argparse
    global OUT, TASK_ID
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--capacity-proof',type=Path)
    ap.add_argument('--capacity-proof-sha256')
    a = ap.parse_args()
    bindings(False)
    runtime = qualified_numeric_runtime()
    if a.preflight_only:
        print(json.dumps({'sources_passed': True, 'qualified_runtime': runtime, 'task_contacted': False, 'numeric_started': False}))
        return
    assert a.output and a.output.is_absolute() and a.output.is_relative_to(BASE)
    OUT = a.output
    authority()
    TASK_ID = json.loads((U / 'unit6-submission.json').read_bytes())['task_id']
    bindings()
    assert not OUT.exists() and (not any((x.is_symlink() for x in [OUT, *OUT.parents])))
    task = Task.get_task(task_id=TASK_ID)
    task.reload()
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == BOOTSTRAP
    status = str(task.status)
    if status not in ('completed', 'failed', 'stopped'):
        print(json.dumps({'task_id':TASK_ID,'status':status,'numeric_attempt_consumed':False,'no_polling_loop':True}))
        return
    if status == 'completed':
        if not a.capacity_proof or not a.capacity_proof_sha256:
            print(json.dumps(dict(held_exact_collection_capacity_proof_missing=True,numeric_attempt_consumed=False)))
            return
        from disk_collection_capacity_gate import require_current_disk_capacity as require_current_capacity
        capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256)
    else:
        from disk_failed_preservation_capacity_gate import require_failed_disk_preservation_capacity as require_failed_preservation_capacity
        capacity = require_failed_preservation_capacity(task,OUT.parent)
    claim = OUT.parent / 'complete-unit6-authorized-Linux-pipeline.once.json'
    runtime = qualified_numeric_runtime()
    # Recheck capacity immediately before the unchanged collector is released.
    capacity = require_current_capacity(task,OUT.parent,a.capacity_proof,a.capacity_proof_sha256) if status == 'completed' else require_failed_preservation_capacity(task,OUT.parent)
    save(claim, {'at': now(), 'PID': os.getpid(), 'task_id': TASK_ID, 'entry_sha256': sha(__file__), 'output': str(OUT), 'source_contract_sha256': PINS['unit6-source-bound-execution-contract.json'], 'new_task_submission': False, 'automatic_retry': False})
    OUT.mkdir()
    save(OUT / 'numeric-runtime-admission.json', runtime)
    save(OUT / 'exact-collection-capacity-admission.json',capacity)
    failure = None
    try:
        save(OUT / 'production-terminal-observed.json', {'at': now(), 'task_id': TASK_ID, 'status': status})
        collected = OUT / 'collection'
        run('registered-artifact-collection', [U / 'collect_complete_unit6_candidate.py', '--output', collected])
        assert status == 'completed', 'Unsuccessful production preserved; no numerical execution or retry'
        evidence = json.loads((collected / 'candidate-production-readback-assessment.json').read_bytes())
        assert evidence['registered_and_all_replay_member_full_SHA_reread'] is True
        assert evidence['complete_production_events'] == 304 and evidence['original_work_cap'] == 65536
        code = run('six-independent-checks', [P / 'run_complete_unit6_six_checks_linux.py', '--collected', collected, '--execution-contract', U / 'unit6-source-bound-execution-contract.json'])
        run('terminal-full-SHA-readback', [P / 'collect_unit6_six_checks_linux.py', '--collected', collected, '--observed-supervisor-exit-code', str(code)])
        proof = collected / 'independent-output-prefilter/unit6-six-checks-terminal-full-readback.json'
        result = json.loads(proof.read_bytes())
        assert result['complete_unit6_six_independent_checks_passed'] is True
        save(OUT / 'authorized-unit6-complete.json', {'at': now(), 'task_id': TASK_ID, 'final_receipt': str(proof), 'sha256': sha(proof), 'full81_accepted': False, 'full_A_K_complete': False})
    except BaseException:
        failure = traceback.format_exc()
        save(OUT / 'pipeline-failure.json', {'at': now(), 'traceback': failure, 'automatic_retry': False, 'outputs_preserved': True, 'teacher_modified': False})
        raise
    finally:
        save(OUT / 'pipeline-terminal.json', {'at': now(), 'failure': failure, 'teacher_modified': False, 'automatic_retry': False, 'source_deleted': False})
if __name__ == '__main__':
    main()
