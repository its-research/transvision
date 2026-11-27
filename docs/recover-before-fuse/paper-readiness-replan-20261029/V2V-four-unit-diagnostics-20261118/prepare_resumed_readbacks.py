"""Prepare per-unit archive readers for the eventual four-slot remaining-event producer."""
import json
from pathlib import Path
import sys

from prepare_remaining_slots import BATCH, CASES, sha, read, save, runner

REFERENCE_READER='ddd14871fca63707469fe64c4724348e0917235c7b237dd5b1483588c5a45e94'


def make_reader(src, unit, event, spec):
    start=spec['start']
    head=src.index("prep=json.loads(")
    stop=src.index("assert urlsplit(artifact.url)",head)
    src=src[:head]+f"""work=here.parent
base=work/'four-unit-diagnostics-20261118'/'remaining-5-23-32-77'
qualified=json.loads((base/'unit{unit}-eligible.json').read_bytes())
assert qualified['batch']=={BATCH!r} and qualified['unit']=={unit} and qualified['event']=={event}
prep={{'event_id':qualified['readback']['event_id']}}
task=Task.get_task(task_id=job['task_id'])
source=(base/'worker.py').read_bytes()
assert task.id!={BATCH!r}
assert task.data.script.diff.encode()==source and hashlib.sha256(source).hexdigest()==job['worker_script_sha256']
key='unit{unit}-remaining-terminal'
while key not in task.artifacts and str(task.status) in ('created','queued','in_progress'):
    time.sleep(20)
    task.reload()
entry=task.artifacts[key]
assert urlsplit(entry.url)[:2]==('http','10.100.34.118:8081') and 0<entry.size<1024**2
headers=Session().add_auth_headers({{'Accept-Encoding':'identity'}})
with requests.get(entry.url,headers=headers,stream=True,allow_redirects=False,timeout=(15,120)) as response:
    response.raise_for_status()
    raw=response.raw.read(entry.size+1)
assert (len(raw),hashlib.sha256(raw).hexdigest())==(entry.size,entry.hash)
receipt=json.loads(raw)
assert receipt['unit']=={unit} and receipt['exit_code']==0 and receipt['input_task']=={BATCH!r}
assert receipt['checkpoint']==qualified['database'] and receipt['runner_sha256']==qualified['runner_sha256']
assert receipt['archive']['name']=='unit{unit}-complete-resume' and receipt['independent_numeric_accepted'] is False
artifact=task.artifacts[receipt['archive']['name']]
assert (artifact.size,artifact.hash)==(receipt['archive']['bytes'],receipt['archive']['sha256'])
"""+src[stop:]
    src=src.replace("staging=Path('/dev/shm')/f'v2v-unit41-complete-resume-{os.getuid()}'",
                    f"import tempfile\nstaging=Path(tempfile.mkdtemp(prefix='v2v-unit{unit}-four-slot-complete-',dir='/dev/shm'))")
    src=src.replace('staging.mkdir(mode=0o700)','')
    src=src.replace("==(310,34,39651,65536)",f"==({spec['events']},{spec['remaining']},{spec['factor_rows']},65536)")
    src=src.replace('list(range(276,310))',f'list(range({start},{spec["events"]}))')
    src=src.replace("len(sql_events)==310 and sql_events[275]",f"len(sql_events)=={spec['events']} and sql_events[{event}]")
    src=src.replace('sql_events[276:]',f'sql_events[{start}:]')
    src=src.replace('ordinal<276',f'ordinal<{start}')
    src=src.replace("terminal['original_276_history_sha256']",f"terminal['original_{start}_history_sha256']")
    src=src.replace('events=310,factor_rows=39651,resumed_events=34',f"events={spec['events']},factor_rows={spec['factor_rows']},resumed_events={spec['remaining']}")
    compile(src,f'unit{unit}-archive-readback','exec')
    return src


def main():
    work=Path(sys.argv[1]).resolve()
    src=(work/'unit41-event275-materialized-prefix-candidate/readback_resume.py').read_text()
    assert sha(src.encode())==REFERENCE_READER
    plan=read(work/'four-unit-diagnostics-20261118/batch-5-23-32-77/plan.json')
    for unit,event in CASES:
        _,spec=runner(work,plan['inputs'][str(unit)],unit,event)
        root=work/f'unit{unit}-four-slot-resume-candidate'
        root.mkdir(exist_ok=True)
        reader=make_reader(src,unit,event,spec)
        save(root/'readback_resume.py',reader)
        print(unit,root.name,sha(reader.encode()))


if __name__=='__main__':
    main()
