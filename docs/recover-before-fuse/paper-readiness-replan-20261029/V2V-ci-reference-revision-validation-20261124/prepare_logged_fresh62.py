"""Rebind the original unit 62 check to eight disjoint ranks and live, completed-row counts."""
import ast
import json
import os
import tempfile
from build_revised_fresh import sources
from collect_revised_coverage import CoverageReader, ROOT
from prepare_control_census import digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from start_revised_structure_causal import replace_once

ORIGINAL='be2c3e2456ea426e9b2f92905625d5b3'
RECORD=ROOT/'unit62-eight-rank-replacement.json'


def rank_files(files):
    driver=files['historical_fresh_driver.py']
    assert driver.count('== 4')==2 and driver.count('workers=4')==1
    files['historical_fresh_driver.py']=driver.replace('== 4','== 8').replace('workers=4','workers=8')
    engine=files['parallel_fresh_state.py']
    engine=replace_once(engine,'        self._connection = connection',"""        self._counts = dict(states=0,events=0)
        self._printed = 0.0
        self._connection = connection""")
    engine=replace_once(engine,'        sql, parameters = partition_query',"""        kind = 'states' if STATE_QUERY.fullmatch(sql) else 'events' if sql == EVENT_QUERY else None
        sql, parameters = partition_query""")
    files['parallel_fresh_state.py']=replace_once(engine,'        return self._connection.execute(sql, parameters)',"""        cursor = self._connection.execute(sql, parameters)
        if kind is None:
            return cursor
        def completed_rows():
            for row in cursor:
                yield row
                self._counts[kind] += 1
                now = time.monotonic()
                if self._counts[kind] == 1 or now - self._printed >= 30:
                    _PROGRESS_QUEUE.put(dict(kind='verified_rows',rank=self._rank,workers=self._workers,
                        pid=os.getpid(),progress=dict(self._counts)))
                    self._printed = now
        return completed_rows()""")


def prepare():
    c=CoverageReader();original=c.get_task(ORIGINAL);program=original['script']['diff']
    assert digest(program.encode())=='c2f3af327c22bf1eef6255fe2cb67a530ede7dc644e29e213b30c93c71d5a61d'
    files=sources();files.pop('revised_fresh_driver.py');files['historical_fresh_driver.py']=(ROOT/'historical_fresh_driver.py').read_text()
    before=repr(files);rank_files(files)
    for name,body in files.items():compile(body,name,'exec')
    program=replace_once(program,before,repr(files))
    marker="with log.open('xb') as f:rc=subprocess.run([sys.executable,'-Bu',*args],env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode"
    program=replace_once(program,marker,"rc=stream_steps(args,env,d,log,n,k)")
    base=(ROOT.parent/'V2V-fresh-state-multicore-20261125'/'cpu4-a100-5-23-32-77.py').read_text()
    node,=[x for x in ast.parse(base).body if getattr(x,'name','')=='cpu4_stream']
    forward=ast.get_source_segment(base,node).replace('def cpu4_stream','def stream_steps').replace('CPU4_UNIT_PROGRESS','UNIT_STEP')
    program=replace_once(program,'def run_semantics(task,root):',forward+'\n\ndef run_semantics(task,root):')
    program=replace_once(program,"    os.environ['CUDA_VISIBLE_DEVICES']=''","    assert len(os.sched_getaffinity(0)) >= 8\n    os.environ['CUDA_VISIBLE_DEVICES']=''")
    compile(program,'fresh62_steps.py','exec');sha=digest(program.encode())
    job=register_derived_task(c,original,'V2V 8-process fresh state 62 steps '+sha[:12],'fresh62_steps.py',program)
    save_once(RECORD,encoded(dict(task=job['id'],source_sha256=sha,prior=ORIGINAL,workers=8)))
    print(job['id'],job['status'],flush=True)
    if original['status']=='in_progress':
        assert not any(a['key']=='unit62-independent-fresh_state' for a in original['execution'].get('artifacts',[]))
        print(c._api('tasks.stop',dict(task=ORIGINAL,force=False)),flush=True)
    if original['status']!='stopped':return
    for kind in ('fresh-state','semantic'):
        path=ROOT/f'historical-unit62-{kind}-task.json'
        registration=json.loads(path.read_bytes())
        if registration['readback']['task']==job['id']:continue
        assert registration['readback']['task']==ORIGINAL
        save_once(ROOT/('original-four-rank-'+path.name),path.read_bytes())
        registration['readback']['task']=job['id']
        if kind=='fresh-state':registration.update(task=job['id'],source_sha256=sha)
        with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f:f.write(encoded(registration))
        os.replace(f.name,path)
    print(enqueue_on_idle_four(c,job['id'],pool_hosts={'GPU4-A100':'10.100.34.18-A100'}),flush=True)

if __name__=='__main__':prepare()
