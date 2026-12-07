"""Replace the queued four-unit batch after verifying its production-sample control."""
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path

from collect_revised_coverage import CoverageReader, document
from optimize_historical_quartet import BASE_PIN, UNITS, build, runtime_files
from prepare_a100_four_unit_batch import WORKERS
from prepare_control_census import ROOT, digest, encoded, idle_queue, metadata_for, register_derived_task, save_once
from quartet_profiles import HOSTS, PROFILE, build_profile
from queue_pending_a100_quartets import RECORDS, record

REG=RECORDS/'historical-optimized.json'
ORIG=RECORDS/'historical.json'


def verify_profile(c,parent):
    reg=record(PROFILE)
    t=c._api('tasks.get_by_id',dict(task=reg['task']))['task']
    assert t['parent']==parent['id'] and t['status']=='completed'
    assert digest(t['script']['diff'].encode())==reg['source_sha256']==digest(build_profile(parent).encode())
    data,raw=document(c,t,'quartet-profile')
    assert data['task']==t['id'] and data['worker']==t['last_worker'] and data['production_acceptance'] is False
    files=runtime_files()
    assert data['source_pins']=={k:digest((ROOT/k).read_bytes()) if k=='quartet_kernel_control.py' else digest(files[k].encode()) for k in ('revised_oracle.py','quartet_prefix_kernel.py','quartet_kernel_control.py')}
    assert set(map(int,data['units']))==set(UNITS)
    import ast
    specs=next(ast.literal_eval(n.value) for n in ast.parse(parent['script']['diff']).body
               if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='SPECS')
    for s in specs:
        n=s['unit']
        r=data['units'][str(n)]
        assert r['readback']==s['readback'] and r['baseline']['result']==r['optimized']['result']
        result = r['optimized']['result']
        assert result['state_count'] == 64 and result['output_count'] > 0
        for key in ('handles_sha256','states_sha256','groups_sha256','outputs_sha256'):
            assert len(bytes.fromhex(result[key])) == 32
        j,_=document(c,c.get_task(s['readback']['task']),s['readback']['key'])
        assert r['database_sha256']==j['database']['sha256']
    meta=metadata_for(t,'quartet-profile')
    ref=dict(task=t['id'],key=meta['key'],sha256=meta['hash'],bytes=meta['content_size'])
    save_once(RECORDS/'historical-packed-profile-readback.json',raw)
    return data,ref,specs


def verify_active():
    c = CoverageReader()
    reg = record(REG)
    job = c.get_task(reg['task'])
    assert job['parent'] == reg['parent'] and digest(job['script']['diff'].encode()) == reg['source_sha256']
    assert c.get_task(reg['parent'])['status'] == 'created'
    print('optimized quartet', job['id'], reg['queue'], job['status'], flush=True)
    return job


def dispatch():
    if REG.is_file():
        return verify_active()
    c=CoverageReader()
    def read(tid):return c._api('tasks.get_by_id',dict(task=tid))['task']
    def placement():return c._api('queues.get_all',dict(page_size=200))['queues'],c._api('workers.get_all',{})['workers']
    origin=record(ORIG);old=origin['task']
    parent=read(old)
    assert tuple(origin['units'])==UNITS and digest(parent['script']['diff'].encode())==BASE_PIN
    data,ref,specs=verify_profile(c,parent)
    host=data['worker'].split(':')[0]
    pool,=[q for q,h in HOSTS.items() if h==host]
    workers=(*WORKERS,*(host+':'+group for group in ('gpu0,1,2,3','gpu4,5,6,7')))
    peak=max(r['optimized']['measured']['peak_virtual_kib'] for r in data['units'].values())*1024
    source=build(parent['script']['diff'],workers,ref,peak)
    pin=digest(source.encode())
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        original=read(old)
        if original['status'] not in ('queued','created'):
            print('Original batch already claimed:',original['status'],old)
            return
        q,ws=placement()
        a100,=[row for row in q if row['id']==origin['queue_id']]
        replacement=register_derived_task(c,original,'V2V optimized units 44 71 75 78 '+pin[:14],'optimized_quartet.py',source)
        tid=replacement['id']
        if replacement['status']=='created':
            dest=idle_queue(q,ws,datetime.now(timezone.utc),pool_hosts={pool:host})
            if dest:
                from quartet_resources import plan
                now=datetime.now(timezone.utc).timestamp()
                stats=c._api('workers.get_stats',dict(worker_ids=[data['worker']],from_date=now-150,to_date=now,interval=30,
                    items=[dict(key='memory_free',category='avg')]))['workers']
                series=[a for w in stats for m in w['metrics'] if m['metric']=='memory_free' for a in m['stats'] if a['values']]
                try:
                    if not series or now-series[0]['dates'][-1]/1000>120:
                        raise ValueError('no fresh worker memory sample')
                    # The container repeats admission against its actual affinity and cgroup limits.
                    plan(16,int(series[0]['values'][-1]*2**20),peak)
                except ValueError as error:
                    print('Alternate capacity:',error,flush=True)
                    dest=None
            dest=dest or a100['id']
            if original['status']=='queued':
                assert [e['task'] for e in a100['entries']].count(old)==1
                c._api('tasks.dequeue',dict(task=old))
            assert read(old)['status']=='created'
            try:
                assert c._api('tasks.enqueue',dict(task=tid,queue=dest))['queued']==1
            except BaseException:
                if read(tid)['status']=='created' and read(old)['status']=='created':
                    c._api('tasks.enqueue',dict(task=old,queue=a100['id']))
                raise
        active=read(tid)
        assert active['status'] in ('queued','in_progress','completed') and read(old)['status']=='created'
        q,ws=placement()
        port,=[j for j in q if j['id']==active['execution']['queue']]
        assert old not in [e['task'] for j in q for e in j['entries']]
        if active['status']=='queued':
            assert tid in [e['task'] for e in port['entries']] or read(tid)['status'] in ('in_progress','completed')
        registration=dict(task=tid,parent=old,source_sha256=pin,queue=port['name'],units=list(UNITS),specs=specs,profile=ref,
                          reference_sha256=origin['reference_sha256'],eligible_workers=list(workers))
        save_once(REG,encoded(registration))
        print('optimized quartet',tid,port['name'],active['status'],flush=True)


if __name__=='__main__':
    dispatch()
