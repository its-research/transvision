"""Stage one archive and dispatch the remaining four independent checks for unit 52."""
import ast
from pathlib import Path
import json
import textwrap

from collect_revised_coverage import CoverageReader, ROOT
from prepare_control_census import digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_historical_semantics import PARENT, build, build_fresh, verified_inputs
from prepare_logged_fresh62 import rank_files
from start_revised_structure_causal import replace_once
from start_revised_raw_factors import POOLS
from build_revised_fresh import sources

HOST='10.100.34.130-5090'


def program(parent,row,prior,pin,review):
    src=build_fresh(parent,row,prior,pin,review)
    files=sources();files.pop('revised_fresh_driver.py');files['historical_fresh_driver.py']=(ROOT/'historical_fresh_driver.py').read_text()
    old=repr(files);rank_files(files);src=replace_once(src,old,repr(files))
    base=build(parent,row,prior,pin)
    marker="                    with log.open("
    start=base.index("                    args=[str(v/'run_frozen_semantic_check.py')")
    semantic_args=base[start:base.index(marker,start)]
    start=src.index("                    args=[str(root/'historical_fresh_driver.py')")
    end=src.index(marker,start)
    src=src[:start]+"                    if k=='fresh_state':\n"+textwrap.indent(src[start:end],'    ')+"                    else:\n"+textwrap.indent(semantic_args,'    ')+src[end:]
    forward=(ROOT.parent/'V2V-fresh-state-multicore-20261125'/'cpu4-a100-5-23-32-77.py').read_text()
    node,=[n for n in ast.parse(forward).body if getattr(n,'name',None)=='cpu4_stream']
    src=replace_once(src,'def run_semantics(task,root):',ast.get_source_segment(forward,node).replace('CPU4_UNIT_PROGRESS','UNIT52_STEP')+'\n\ndef run_semantics(task,root):')
    src=replace_once(src,"with log.open('xb') as f:rc=subprocess.run([sys.executable,'-Bu',*args],env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode","rc=cpu4_stream(args,env,d,log,n,k)")
    src=replace_once(src,"                for k in ('fresh_state',):","""                from concurrent.futures import ThreadPoolExecutor
                from threading import Lock
                lock=Lock()
                def publish(*args,**kwargs):
                    with lock:return task.upload_artifact(*args,**kwargs)
                def verify(k):""")
    start=src.index('                def verify(k):');end=src.index('        except Exception:',start)
    src=src[:start]+src[start:end].replace('task.upload_artifact(','publish(').replace('flush=True);continue','flush=True);return')+"""                with ThreadPoolExecutor(4) as pool:
                    list(pool.map(verify,('fresh_state','structure','causal','conditional_action_search')))
"""+src[end:]
    workers=tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7'))
    src=replace_once(src,'assert worker in '+repr(workers),'assert len(os.sched_getaffinity(0))>=8 and worker in '+repr(tuple(HOST+':'+g for g in ('gpu0,1,2,3','gpu4,5,6,7'))))
    compile(src,'unit52_checks.py','exec')
    return src


def main(dispatch=True):
    c=CoverageReader();args=verified_inputs(c,52,None)
    if not args:return
    row,prior,pin,review=args
    parent=c.get_task(PARENT)
    src=program(parent['script']['diff'],*args);sha=digest(src.encode())
    job=register_derived_task(c,parent,'V2V unit52 four independent checks eight fresh ranks '+sha[:12],'unit52_checks.py',src)
    registration=dict(unit=52,task=job['id'],source_sha256=sha,raw_task=prior,readback=pin,review_sha256=review)
    for label in ('fresh-state','semantic'): save_once(ROOT/f'historical-unit52-{label}-task.json',encoded(registration))
    queue=enqueue_on_idle_four(c,job['id'],pool_hosts={'GPU4-5090':HOST}) if dispatch else None
    print(job['id'],job['status'],queue,flush=True)

if __name__=='__main__':main()
