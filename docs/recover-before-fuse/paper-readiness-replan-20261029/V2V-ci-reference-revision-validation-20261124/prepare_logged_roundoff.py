"""Run independent per-rank roundoff reviews with live CI counts on a free quartet."""
import ast
import base64
import inspect
import json
from pathlib import Path

from collect_revised_coverage import CoverageReader, ROOT
from prepare_control_census import digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once
from prepare_same_sequence_ci_controls import assignments
from direct_ci_case import PREFILTER
from start_revised_structure_causal import replace_once


def run_group():
    import base64
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    import tempfile
    from threading import Lock
    from clearml import Task
    task = Task.init()
    assert Task.get_task(task_id=task.id).data.last_worker in WORKERS
    assert len(os.sched_getaffinity(0)) >= len(ROWS)*8
    publish = Lock()
    def run(row):
        n = row['unit']
        with tempfile.TemporaryDirectory(dir='/clearml_agent_cache') as tmp:
            d = Path(tmp).resolve()
            for name in ('inputs','work','out'):
                (d/name).mkdir()
            inputs = d/'inputs'
            (inputs/'runtime.zip').write_bytes(base64.b64decode(PACKAGE))
            (inputs/'decision.json').write_bytes(DECISION.encode())
            (inputs/'stage.json').write_text(json.dumps(STAGE,sort_keys=True))
            prior = row['prior']
            checked_download(Task.get_task(task_id=prior['task']),prior['key'],prior,inputs/f'unit{n}-prior.json')
            arc = row['archive']
            checked_download(Task.get_task(task_id=arc['task']),arc['key'],arc,inputs/f'unit{n}.tar.gz')
            program = d/'review.py'
            program.write_text(PROGRAM)
            env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',BLIS_NUM_THREADS='1')
            print('ROUND_START',n,row['histories'],row['steps'],flush=True)
            subprocess.run([sys.executable,'-Bu',str(program),str(n)],env=env,check=True)
            output = d/'out'/f'unit{n}'
            report = json.loads((output/'roundoff-review.json').read_bytes())
            with publish:
                for path in sorted(output.glob('*')):
                    if path.name != 'roundoff-review.json' and not path.name.endswith('-result.json'):continue
                    assert task.upload_artifact(f'unit{n}-'+path.stem,path,wait_on_upload=True)
            assert report['within_registered_tolerance'] and report['prior_nonbitwise_count_reproduced']
            print('ROUND_COMPLETE',n,report['counts'],flush=True)
    with ThreadPoolExecutor(len(ROWS)) as pool:list(pool.map(run,ROWS))
    task.flush(wait_for_uploads=True)
    task.mark_completed()


def prepare(a100_control=False):
    c=CoverageReader()
    parent=c.get_task('920921ebe9cc49e49d50320609a58e8a')
    template=c.get_task('b72347778d644d59bae9a95419e8f522')['script']['diff']
    runtime=assignments(template,{'PACKAGE','PACKAGE_SHA','FILES'})
    assert digest(base64.b64decode(runtime['PACKAGE']))=='8abf20e0d3d7e0edd48b76c6a71036cd25b3fc3230fce617f10a905449e1a1c9'
    download,=[ast.get_source_segment(template,x) for x in ast.parse(template).body if getattr(x,'name','')=='checked_download']
    decision=(ROOT/'project-acceptance-reference.json').read_text()
    rows=[]
    for n in (52,80):
        job=c.get_task('1fd38dec8c154286a2da5fad4b8a5d7e') if n==52 else parent
        key='unit52-ci-late-history-readback' if n==52 else 'unit80-resumed-ci-review'
        a=metadata_for(job,key);raw=c.read_artifact(a);assert digest(raw)==a['hash'] and len(raw)==a['content_size']
        r=json.loads(raw);assert r['unit']==n and job['status']=='completed'
        prior=dict(task=job['id'],key=key,bytes=len(raw),sha256=digest(raw))
        if n==52:
            seal,=[v for v in json.loads((ROOT/'historical-runtime-source-bindings.json').read_bytes())['source_bound_units'] if v['unit']==n]
            h=r['evidence'];arc=dict(seal['archive'],task=seal['task']);db=dict(seal['registered_db'],member=None)
            assert r['archive']==seal['archive'] and r['database']==seal['registered_db'] and not r['requires_recursive_candidate_replay']
            totals=(h['late_histories'],h['intermediate_CI_calls'],h['final_states_differing_at_bit_level'])
            manifest=h['runtime_manifest_sha256']
        else:
            spec=json.loads((ROOT/'resumed-activation-inputs/unit80.json').read_bytes());arc=spec['archive'];db=spec['database']
            assert r['archive']==arc and r['database_sha256']==db['sha256'] and r['requires_roundoff_review'] and not r['requires_recursive_replay']
            totals=(r['late_histories'],r['logical_late_ci_steps'],r['non_bitwise_final_states'])
            manifest=PREFILTER
        art=metadata_for(c.get_task(arc['task']),arc['key']);assert (art['hash'],art['content_size'])==(arc['sha256'],arc['bytes'])
        rows.append(dict(unit=n,prior=prior,prior_task=job['id'],prior_sha=digest(raw),archive=arc,database=db,
                         manifest=manifest,histories=totals[0],steps=totals[1],prior_differing=totals[2]))
    src=(ROOT/'roundoff_216.py').read_text()
    for old,new in [('Path(\'/inputs\')',"Path(__file__).parent/'inputs'"),("Path('/result')","Path(__file__).parent/'out'"),("Path('/clearml_agent_cache')","Path(__file__).parent/'work'"),
                    ("(f'unit{n}-prior.json' if n==53 else f'unit{n}-prior.json.gz')","f'unit{n}-prior.json'"),
                    ("if item.name!=pin['member']: continue","if pin['member'] is None:\n                if not (item.isfile() and item.size==pin['bytes'] and item.name.endswith('.sqlite')):continue\n            elif item.name!=pin['member']:continue"),
                    ("    def tick(status):","    def tick(status):\n        print('ROUND_STEP',unit,rank,os.getpid(),status,counts['histories'],counts['ci_steps'],flush=True)")]:
        src=replace_once(src,old,new)
    compile(src,'review.py','exec')
    if a100_control:
        first=c.get_task('df9b01441fb94c98936391dd8e2a1ced')
        from collect_revised_coverage import document
        observation,_=document(c,first,'unit80-roundoff-review')
        assert observation['within_registered_tolerance'] and not observation['prior_nonbitwise_count_reproduced']
        rows=[row for row in rows if row['unit']==80]
        assert parent['last_worker'].startswith('10.100.34.18-A100:')
    stage=dict(units=rows,decision_sha=digest(decision.encode()),files=runtime['FILES'],package_sha=runtime['PACKAGE_SHA'])
    hosts={'GPU4-5090':'10.100.34.130-5090','GPU4-A100':'10.100.34.18-A100'}
    if a100_control:hosts={"GPU4-A100":"10.100.34.18-A100"}
    const=dict(PROGRAM=src,ROWS=rows,STAGE=stage,DECISION=decision,PACKAGE=runtime['PACKAGE'],
               WORKERS=[host+':'+cards for host in hosts.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7')])
    program='import hashlib, requests\nfrom urllib.parse import urlsplit\nfrom clearml.backend_api.session import Session\n'
    program+=''.join(k+'='+repr(v)+'\n' for k,v in const.items())+download+'\n'+inspect.getsource(run_group)+"\nif __name__=='__main__':run_group()\n"
    compile(program,'logged_roundoff.py','exec');sha=digest(program.encode())
    job=register_derived_task(c,parent,'V2V 8-process roundoff '+('80 A100 control ' if a100_control else '52 80 ')+sha[:12],'logged_roundoff.py',program)
    save_once(ROOT/f'logged-roundoff-{sha[:12]}.json',encoded(dict(task=job['id'],source_sha256=sha,units=rows)))
    print(job['id'],job['status'],enqueue_on_idle_four(c,job['id'],pool_hosts=hosts),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--a100-control',action='store_true')
    prepare(parser.parse_args().a100_control)
