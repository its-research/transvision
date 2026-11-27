"""Launch four independent existing unit programs in one A100 worker allocation."""
import argparse
import inspect
import json

from prepare_control_census import ROOT, ClearML, digest, encoded, register_derived_task, save_once

WORKERS = ('10.100.34.18-A100:gpu0,1,2,3', '10.100.34.18-A100:gpu4,5,6,7')
RECORDS = {
    35: 'resumed-ci-successor-378690bd89884db1bd026aacfbd59ca3-2a59839fc6a2.json',
    52: 'control52-census-task.json',
    75: 'unit75-production-host-task.json',
    78: 'unit78-production-host-task.json',
}
ENTRY = 'a100_four_unit_batch.py'


def placed_source(unit, source):
    """Adapt the task lifecycle and explicitly identify this allocation."""
    import re
    if unit in (75, 78):
        assert source.count("POOLS = ('10.100.34.130-5090:gpu0,1,2,3', '10.100.34.130-5090:gpu4,5,6,7')") == 1
        source = source.replace("POOLS = ('10.100.34.130-5090:gpu0,1,2,3', '10.100.34.130-5090:gpu4,5,6,7')", 'POOLS = '+repr(WORKERS))
    elif unit == 52:
        old = "assert worker in ('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7','10.100.34.130-5090:gpu0,1,2,3','10.100.34.130-5090:gpu4,5,6,7')"
        assert source.count(old) == 1
        source = source.replace(old, 'assert worker in '+repr(WORKERS))
    source, starts = re.subn(r'(?m)^(    task\s*=\s*)Task\.init\(\)$', r'\1lane_task', source)
    source, ends = re.subn(r'(?m)^    task\.mark_completed\(\)$', '    return', source)
    assert starts == ends == (2 if unit == 35 else 1)
    return source


def run_group():
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import hashlib
    import os
    import shutil
    from threading import Lock
    from clearml import Task

    task = Task.init()
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert __debug__ and worker in WORKERS and len(os.sched_getaffinity(0)) >= len(MEMBERS)
    assert shutil.disk_usage('/clearml_agent_cache').free > REQUIRED_BYTES
    lock = Lock()

    def run(unit, identity, original_pin, placed_pin, entry):
        source = Task.get_task(task_id=identity).data.script.diff
        assert hashlib.sha256(source.encode()).hexdigest() == original_pin
        source = placed_source(unit, source)
        assert hashlib.sha256(source.encode()).hexdigest() == placed_pin

        class Lane:
            id = task.id

            def upload_artifact(self, key, *args, **kwargs):
                if key == 'direct-ci-worker-admission' or key.startswith('qualify-'):
                    key = f'unit{unit}-{key}'
                with lock:
                    return task.upload_artifact(key, *args, **kwargs)

            def flush(self, **kwargs):
                with lock:
                    return task.flush(**kwargs)

        ns = dict(__name__='unit_program', lane_task=Lane())
        exec(compile(source, f'unit{unit}.py', 'exec'), ns)
        print('Starting parallel unit', unit, 'on', worker, 'entry', entry, flush=True)
        ns[entry]()
        print('Finished parallel unit', unit, flush=True)

    failures = {}
    with ThreadPoolExecutor(max_workers=len(MEMBERS)) as pool:
        jobs = {pool.submit(run, *member):member[0] for member in MEMBERS}
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                failures[jobs[job]] = repr(exc)
                print('Failed parallel unit', jobs[job], repr(exc), flush=True)
    task.flush(wait_for_uploads=True)
    if failures:
        raise RuntimeError(str(failures))
    task.mark_completed()


def prepare(c):
    from prepare_direct_ci_batches import CATALOG, CATALOG_SHA
    from prepare_control_census import BINDINGS_SHA
    catalog = CATALOG.read_bytes()
    assert digest(catalog) == CATALOG_SHA
    direct = {r['unit']:r for r in json.loads(catalog)['units']}
    bindings = (ROOT/'historical-runtime-source-bindings.json').read_bytes()
    assert digest(bindings) == BINDINGS_SHA
    control, = [r for r in json.loads(bindings)['source_bound_units'] if r['unit']==52]
    resumed = json.loads((ROOT/'resumed-activation-inputs/unit35.json').read_bytes())
    required = sum(row['archive']['bytes'] + row[db]['bytes'] + 128*1024**2 for row, db in (
        (resumed,'database'),(control,'registered_db'),(direct[75],'database'),(direct[78],'database')))
    members = []
    for unit, filename in RECORDS.items():
        rec = json.loads((ROOT/filename).read_bytes())
        job = c.get_task(rec['task'])
        source = job['script']['diff']
        pin = rec.get('source_sha256') or rec['script_sha256']
        assert digest(source.encode()) == pin
        if unit == 35:
            parent = job
        assert parent['container']['image'] == job['container']['image']
        assert parent['script']['requirements'] == job['script']['requirements']
        placed = placed_source(unit, source)
        compile(placed, f'unit{unit}.py','exec')
        entry = {35:'run_resumed',52:'run',75:'main',78:'main'}[unit]
        members.append((unit,job['id'],pin,digest(placed.encode()),entry))
    src = f'WORKERS = {WORKERS!r}\nMEMBERS = {members!r}\nREQUIRED_BYTES = {required}\n'
    src += inspect.getsource(placed_source)+'\n'+inspect.getsource(run_group)+"\nif __name__=='__main__':\n    run_group()\n"
    compile(src, ENTRY,'exec')
    sha = digest(src.encode())
    job = register_derived_task(c,parent,'V2V A100 parallel 35 52 75 78 '+sha[:12], ENTRY, src)
    rec = dict(task=job['id'],parent=parent['id'],source_sha256=sha,members=members,required_bytes=required,
               archival_residual_repeat_host='A100',production_host_for_units_75_78='10.100.34.130-5090')
    save_once(ROOT/'a100-parallel-35-52-75-78.json',encoded(rec))
    return job


if __name__=='__main__':
    c = ClearML()
    print(prepare(c)['id'])
