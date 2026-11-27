"""Place the paired 16-process raw/factor recovery on ubuntu26-2 GPUs 0–3."""
import argparse
import fcntl
import json
from datetime import datetime, timezone
from collect_revised_coverage import CoverageReader, ROOT
from prepare_control_census import digest, encoded, idle_queue, register_derived_task, save_once
from start_revised_structure_causal import replace_once

ORIGINAL=ROOT/'historical-raw-batch-5b29977908830a.json'
TARGET='ubuntu26-2:gpu0,1,2,3'
UNITS=[75,78]
QUEUE='GPU4-2080ti'


def build(src):
    a=src.index('    assert worker in ')
    b=src.index("    os.environ['CUDA_VISIBLE_DEVICES']",a)
    src=src[:a]+f"""    assert worker=={TARGET!r} and not sys.flags.optimize
    assert Task.get_task(task_id=task.id).data.last_worker==worker
    assert [p['unit'] for p in SPECS]==[75,78]
    print('V2V_PAIR_START',worker,[75,78],'16 processes per unit',flush=True)
"""+src[b:]
    start=src.index('                    with (slot/(stage+\'.log\')).open')
    end=src.index('                    log=slot/',start)
    src=src[:start]+"""                    with (slot/(stage+'.log')).open('xb') as logstream:
                        command=[sys.executable,'-Bu',str(slot/'parallel_checks.py'),str(num),stage,*map(str,cmd)]
                        with subprocess.Popen(command,env=env,cwd=slot,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as proc:
                            for line in proc.stdout:
                                logstream.write(line)
                                if line.startswith(b'V2V_PAIR_STEP '):print(line.decode().rstrip(),flush=True)
                            rc=proc.wait()
"""+src[end:]
    code=(ROOT/'paired_persistent_checks.py').read_text()
    compile(code,'parallel_checks.py','exec')
    src=replace_once(src,'                def run(stage,cmd,out):','                (slot/\'parallel_checks.py\').write_text('+repr(code)+')\n                def run(stage,cmd,out):')
    compare=(ROOT/'unit52_archive_steps.py').read_text()
    compare=compare.replace('import sqlite3','import sqlite3\nWIDTH=16').replace('events>=8','events>=WIDTH').replace('events*i//8 for i in range(9)','events*i//WIDTH for i in range(WIDTH+1)').replace('len(positions)==9','len(positions)==WIDTH+1').replace('ProcessPoolExecutor(8,','ProcessPoolExecutor(WIDTH,').replace('manager.Barrier(8)','manager.Barrier(WIDTH)').replace('range(8)','range(WIDTH)').replace('in rows})==8','in rows})==WIDTH').replace("'UNIT52_ARCHIVE_STEP',rank","'ARCHIVE_STEP',directory.name,rank,os.getpid()")
    first=src.index("                    for n,col in [('audit.jsonl','audit')")
    end=src.index('                db_sha=sha(dbfile)',first)
    # Each lane has its own subprocess entry and working directory.
    compare+="\nif __name__=='__main__':\n    import sys\n    compare_streams(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))\n"
    compile(compare,'archive_steps.py','exec')
    src=src[:first]+"""                    check=slot/'archive_steps.py'
                    check.write_text(ARCHIVE_CHECK)
                    subprocess.run([sys.executable,'-Bu',str(check),str(slot),str(dbfile),str(len(expected))],check=True)
""".replace('ARCHIVE_CHECK',repr(compare))+src[end:]
    compile(src,'paired_raw_16.py','exec')
    return src


def main(dispatch=False):
    c=CoverageReader()
    reg=json.loads(ORIGINAL.read_bytes());old=c.get_task(reg['task'])
    assert reg['units']==UNITS and digest(old['script']['diff'].encode())==reg['source_sha256']
    assert old['status']=='created'
    src=build(old['script']['diff']);sha=digest(src.encode())
    parent=c.get_task(reg['member_tasks'][0])
    job=register_derived_task(c,parent,'V2V paired units 75 78 RTX2080Ti 16 processes each '+sha[:14],'paired_raw_16.py',src)
    record=dict(task=job['id'],source_sha256=sha,original=old['id'],original_sha256=reg['source_sha256'],
                units=UNITS,member_tasks=reg['member_tasks'],worker=TARGET,processes_per_unit=16)
    save_once(ROOT/f"historical-raw-placement-{old['id']}.json",encoded(record))
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        workers=c._api('workers.get_all',{})['workers']
        queues=c._api('queues.get_all',dict(page_size=200))['queues']
        qid=idle_queue(queues,workers,datetime.now(timezone.utc),pool_hosts={QUEUE:'ubuntu26-2'})
        listeners=[w['id'] for w in workers if not w.get('task') and any(q['name']==QUEUE for q in w.get('queues',[]))]
        if dispatch and job['status']=='created' and qid and listeners==[TARGET]:
            assert c._api('tasks.enqueue',dict(task=job['id'],queue=qid))['queued']==1
    print(c._api('tasks.get_all',dict(id=[job['id']],only_fields=['id','name','status','last_worker']))['tasks'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch', action='store_true')
    main(dispatch=parser.parse_args().dispatch)
