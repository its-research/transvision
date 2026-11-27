"""Register a pair of 16-process CI pools derived from the verified serial step attempt."""
import base64
import inspect
import json
from pathlib import Path

from prepare_control_census import ROOT, ClearML, digest, encoded, register_derived_task, save_once
from start_revised_structure_causal import replace_once
from prepare_resumed_step_retry import RECORD as SERIAL_RECORD, OLD, A100, QUEUE
import unit53_216_steps as hooks

RECORD = ROOT/'resumed-pool16-retry-62-80.json'
ENTRY = 'review-resumed-ci-pools.py'


def bundle():
    counter = inspect.getsource(hooks.Steps)
    counter = replace_once(counter, 'attempt=ATTEMPT','attempt')
    counter = replace_once(counter,"path.open('x', buffering=1)","gzip.open(path, 'xt', compresslevel=1)")
    counters = 'import ast, inspect, gzip, time, json\n' + counter + '\n' + inspect.getsource(hooks.instrument)
    core = (ROOT/'unit53_216_steps8.py').read_text()
    core = replace_once(core, 'from unit53_216_steps import Steps, instrument',
        'from step_counters import instrument\nfrom rank_progress import ReplaySteps as Steps, collect_reports, cpu_limits')
    core = replace_once(core, 'WORKERS = 8', 'WORKERS = 16')
    core = replace_once(core, "OUT = Path('/result/steps')", "OUT = Path.cwd() / 'steps16'")
    core = replace_once(core, "ATTEMPT = 'ssh216-unit53-ci-steps8-20261126'", "ATTEMPT = os.environ['V2V_REPLAY_ATTEMPT']")
    core = replace_once(core, 'reports = [f.result() for f in futures]', 'reports = collect_reports(futures, census, OUT)')
    core = replace_once(core, "steps.emit('review_start', unit=53, workers=WORKERS)",
        "steps.emit('review_start', unit=int(os.environ['V2V_REPLAY_UNIT']), workers=WORKERS, **cpu_limits())")
    files = {'parallel_entry.py':core, 'rank_progress.py':(ROOT/'resumed_ci_rank_progress.py').read_text(),
             'step_counters.py':counters}
    for name,text in files.items():
        compile(text,name,'exec')
    return files


def build(serial):
    from prepare_resumed_step_retry import entry_source
    # Replace only the diagnostic launcher and persisted trace format of the serial checker.
    runtime=entry_source().encode()
    old=f"""        step_code=base64.b64decode({base64.b64encode(runtime).decode()!r},validate=True)
        assert hashlib.sha256(step_code).hexdigest()=={digest(runtime)!r}
        (root/'step_entry.py').write_bytes(step_code)"""
    files={name:(digest(src.encode()),base64.b64encode(src.encode()).decode()) for name,src in bundle().items()}
    src=replace_once(serial,old, f"""        for name,(pin,blob) in {files!r}.items():
            code=base64.b64decode(blob,validate=True)
            assert hashlib.sha256(code).hexdigest()==pin
            (root/name).write_bytes(code)""")
    src=replace_once(src,"cmd = [sys.executable,'-Bu',str(args[0].parent/'step_entry.py'),str(unit),task.id,*map(str,args)]",
        """env.update(V2V_REPLAY_UNIT=str(unit), V2V_REPLAY_ATTEMPT=task.id)
    cmd = [sys.executable,'-Bu',str(args[0].parent/'parallel_entry.py'),*map(str,args)]""")
    src=replace_once(src,"    steps = work/f'unit{unit}-steps.jsonl.gz'", """    import tarfile
    folder = work/'steps16'
    steps = work/f'unit{unit}-steps.tar'
    if folder.exists():
        if status == 0:
            assert (folder/'parent.jsonl.gz').is_file() and (folder/'ranks.json').is_file()
            assert all((folder/f'rank-{rank}.jsonl.gz').is_file() for rank in range(16))
        with tarfile.open(steps,'x') as archive:
            for item in sorted(folder.iterdir()):
                if item.is_file() and item.suffix != '.tmp':
                    archive.add(item, arcname=item.name, recursive=False)""")
    compile(src,ENTRY,'exec')
    return src


def resolve(c,serial,reg):
    if not RECORD.exists():
        return serial,reg
    record=json.loads(RECORD.read_bytes())
    assert record['parent']==serial['id']==reg['task'] and record['units']==reg['units']==[62,80]
    assert record['charge_task']==reg['charge_task'] and record['processes_per_unit']==16
    pool=c.get_task(record['task'])
    assert pool['parent']==serial['id'] and pool['script']['entry_point']==ENTRY
    assert pool['script']['diff']==build(serial['script']['diff']) and digest(pool['script']['diff'].encode())==record['source_sha256']
    assert serial['container']['image']==pool['container']['image'] and serial['script']['requirements']==pool['script']['requirements']
    return pool,dict(reg,**record)


def prepare(c):
    reg=json.loads(SERIAL_RECORD.read_bytes())
    serial=c.get_task(reg['task'])
    assert serial['parent']==reg['parent']==OLD and digest(serial['script']['diff'].encode())==reg['source_sha256']
    src=build(serial['script']['diff'])
    pin=digest(src.encode())
    job=register_derived_task(c,serial,'V2V parallel CI 62 80 with 16 processes per unit '+pin[:12],ENTRY,src)
    save_once(RECORD,encoded(dict(task=job['id'],parent=serial['id'],charge_task=reg['charge_task'],
                                  units=[62,80],processes_per_unit=16,source_sha256=pin)))
    return resolve(c,serial,reg)[0]


if __name__=='__main__':
    print(prepare(ClearML())['id'])
