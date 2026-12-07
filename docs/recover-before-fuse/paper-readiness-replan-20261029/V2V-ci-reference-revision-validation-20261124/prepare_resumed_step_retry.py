"""Bind the 62/80 step-logging attempt to the registered numerical program."""
import base64
import inspect
import json
from pathlib import Path

from prepare_control_census import ROOT, ClearML, digest, encoded, register_derived_task, save_once
from start_revised_structure_causal import replace_once
import unit53_216_steps as hooks

OLD = '61540ba80df44cd0b06d9b667f3dae22'
OLD_SHA = '08b377842bfdd2d3f9c0352df210c65f73ac4f4a26adc1b5a78434f317707e6c'
RECORD = ROOT/'resumed-step-retry-62-80.json'
A100 = '10.100.34.18-A100'
QUEUE = {'GPU4-A100':A100}


def run_step_checker(task, args, work, key, publish):
    import os
    import subprocess
    import sys
    unit = int(key.split('-')[0][4:])
    assert key == f'unit{unit}-resumed-ci-review' and unit in (62, 80)
    log = work/(key+'.log')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    cmd = [sys.executable,'-Bu',str(args[0].parent/'step_entry.py'),str(unit),task.id,*map(str,args)]
    with log.open('x') as out, subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT, text=True) as child:
        for line in child.stdout:
            out.write(line)
            if line.startswith('V2V_STEP '):
                print(line.rstrip(),flush=True)
        status = child.wait()
    steps = work/f'unit{unit}-steps.jsonl.gz'
    with publish:
        if steps.is_file():
            assert task.upload_artifact(f'unit{unit}-steps',steps,wait_on_upload=True)
        if status:
            assert task.upload_artifact(key+'-log',log,wait_on_upload=True)
    if status:
        raise RuntimeError(f'{key} exited {status}')
    assert steps.is_file()


def entry_source():
    # Use the existing exact counters and AST-equivalence checks; compress the full trace.
    steps = replace_once(inspect.getsource(hooks.Steps), "path.open('x', buffering=1)",
                         "gzip.open(path, 'xt', compresslevel=1)")
    steps = replace_once(steps, 'attempt=ATTEMPT', 'attempt')
    return ('import ast, inspect\n'+steps+'\n'+inspect.getsource(hooks.instrument)+'\n'+
            inspect.getsource(hooks.install)+'\n'+(ROOT/'resumed_ci_step_console.py').read_text())


def build(original):
    assert digest(original.encode()) == OLD_SHA
    runtime = entry_source().encode()
    exec(compile(runtime,'step_entry.py','exec'),{'__name__':'instrumentation_check'})
    src = replace_once(original, '        specs=[json.loads', f"""        step_code=base64.b64decode({base64.b64encode(runtime).decode()!r},validate=True)
        assert hashlib.sha256(step_code).hexdigest()=={digest(runtime)!r}
        (root/'step_entry.py').write_bytes(step_code)
        specs=[json.loads""")
    src = replace_once(src,"        run_checker(task,[root/'resumed_ci_case.py'",
                       "        run_step_checker(task,[root/'resumed_ci_case.py'")
    src = replace_once(src,'def run_review(task,',inspect.getsource(run_step_checker)+'\n\ndef run_review(task,')
    compile(src,'review-resumed-ci-steps.py','exec')
    return src


def resolve(c, old, registration, *, latest=True):
    from prepare_a100_5_23_32_35 import ORIGINAL, RECORD as MIXED_RECORD, registered_job
    from prepare_quartet_resumed_ci import BASE as quartet_base, RECORD as quartet_record, resolve as quartet_resolve
    if latest and registration['task']==quartet_base and quartet_record.exists():
        return quartet_resolve(c,old,registration)
    if latest and registration['task']==ORIGINAL and MIXED_RECORD.exists():
        job,reg=registered_job(c)
        assert old['id']==reg['parent'] and registration['units']==[35]
        from queue_pending_a100_quartets import RECORDS, resumed
        quartet = RECORDS / 'resumed.json'
        if quartet.is_file():
            placement = json.loads(quartet.read_bytes())
            parent, source = resumed(c)
            current = c.get_task(placement['task'])
            assert parent['id'] == job['id'] == placement['parent'] == current['parent']
            assert placement['units'] == reg['units'] == [5,23,32,35]
            assert current['script']['diff'] == source and digest(source.encode()) == placement['source_sha256']
            assert current['container']['image'] == job['container']['image']
            assert current['script']['requirements'] == job['script']['requirements']
            return current, dict(registration,task=current['id'],parent=job['id'],
                                 source_sha256=placement['source_sha256'],processes_per_unit=16)
        return job,dict(registration,task=job['id'],parent=old['id'],source_sha256=reg['source_sha256'],processes_per_unit=16)
    if registration['task'] != OLD or not RECORD.exists():
        return old, registration
    rec = json.loads(RECORD.read_bytes())
    job = c.get_task(rec['task'])
    assert rec['parent'] == job['parent'] == old['id'] == OLD
    assert rec['units'] == registration['units'] == [62,80] and rec['charge_task'] == registration['charge_task']
    assert job['script']['diff'] == build(old['script']['diff'])
    assert digest(job['script']['diff'].encode()) == rec['source_sha256']
    assert job['container']['image'] == old['container']['image'] and job['script']['requirements']==old['script']['requirements']
    serial_registration = dict(registration, **rec)
    if latest:
        from prepare_resumed_pool_retry import resolve as resolve_pool
        return resolve_pool(c,job,serial_registration)
    return job,serial_registration


def prepare(c):
    from prepare_resumed_ci_reviews import ENTRY
    old = c.get_task(OLD)
    reg, = [r for r in (json.loads(p.read_bytes()) for p in ROOT.glob('resumed-ci-successor-*.json')) if r['task']==OLD]
    assert reg['units']==[62,80] and reg['source_sha256']==OLD_SHA and old['script']['entry_point']==ENTRY
    src = build(old['script']['diff'])
    sha = digest(src.encode())
    job = register_derived_task(c,old,'V2V resumed CI with live steps 62 80 '+sha[:12], 'review-resumed-ci-steps.py',src)
    save_once(RECORD,encoded(dict(task=job['id'],parent=OLD,units=reg['units'],charge_task=reg['charge_task'],source_sha256=sha)))
    return resolve(c,old,reg,latest=False)[0]


if __name__=='__main__':
    print(prepare(ClearML())['id'])
