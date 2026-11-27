"""Place the next historical review on the tested RTX 3090 quartet."""
import fcntl
from datetime import datetime, timezone
from prepare_direct_ci_batches import (
    ROOT,ClearML,WORKERS,RECORD,build_programs,build_catalog,assert_program,register_derived_task,
    digest,encoded,save_once,enqueue_on_idle_four,json,
)
from prepare_control_census import idle_queue, metadata_for
from rolling_direct_ci import placements, program, validate_group


def main():
    c=ClearML()
    admission=json.loads((ROOT/'revised-3090-admission-task.json').read_bytes())
    t=c.get_task(admission['task'])
    assert t['status']=='completed' and digest(t['script']['diff'].encode())==admission['source_sha256']
    a=metadata_for(t,'semantic-worker-admission')
    data=c.read_artifact(a)
    assert len(data)==a['content_size'] and digest(data)==a['hash']
    worker=json.loads(data)['worker']
    assert worker==t['last_worker']=='10.100.34.27-3090:gpu4,5,6,7'
    from admit_3090_semantic_worker import quartet_available
    if not quartet_available(c,worker):
        print('3090 GPU 4-7 awaiting successful container and NVML recheck');return
    workers=c._api('workers.get_all',{})['workers']
    listeners=[w for w in workers if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))]
    if {w['id'] for w in listeners if not w.get('task')}!={worker}:
        print('tested quartet unavailable or ambiguous');return
    hosts={'GPU4-3090':worker.split(':')[0]}
    queues=c._api('queues.get_all',{'page_size':200})['queues']
    if idle_queue(queues,workers,datetime.now(timezone.utc),pool_hosts=hosts) is None:
        print('tested quartet has no eligible idle queue');return
    reg=json.loads(RECORD.read_bytes())
    programs,_=build_programs(build_catalog())
    rolling=placements()
    candidates=[]
    for job,code in zip(reg['jobs'], programs,strict=True):
        if job['task'] in rolling:
            group=rolling[job['task']]
            if job['task']==group['parents'][0]:
                actual=validate_group(c,group,reg['jobs'],programs)
                if actual['status']=='created':
                    print(group['units'],actual['id'],enqueue_on_idle_four(c,actual['id'],pool_hosts=hosts))
                    return
            continue
        parent=assert_program(c,job,code,reg)
        if parent['status']!='created':continue
        path=ROOT/f"direct-3090-{parent['id']}.json"
        if path.exists():
            alt=c.get_task(json.loads(path.read_bytes())['task'])
            if alt['status']!='created':continue
            print(job['units'],alt['id'],enqueue_on_idle_four(c,alt['id'],pool_hosts=hosts))
            return
        candidates.append((job,code,parent,path))
        if len(candidates)==2:break
    if len(candidates)==2:
        jobs,codes,parents,_=zip(*candidates,strict=True)
        src=program(jobs,codes)
        pin=digest(src.encode())
        units=[n for j in jobs for n in j['units']]
        alt=register_derived_task(c,parents[0],f'V2V 3090 rolling four direct controls {units} '+pin[:14],
                                  parents[0]['script']['entry_point'],src)
        group=dict(task=alt['id'],parents=[t['id'] for t in parents],units=units,source_sha256=pin,
                   worker=worker,admission_sha256=a['hash'])
        save_once(ROOT/f'rolling-direct-3090-{pin[:14]}.json',encoded(group))
        print(units,alt['id'],enqueue_on_idle_four(c,alt['id'],pool_hosts=hosts))
        return
    if candidates:
        job,code,parent,path=candidates[0]
        old=f'POOLS = {WORKERS!r}'
        assert code.count(old)==1
        src=code.replace(old,f'POOLS = {(worker,)!r}')
        pin=digest(src.encode())
        alt=register_derived_task(c,parent,'V2V 3090 direct historical CI '+str(job['units'])+' '+pin[:14],parent['script']['entry_point'],src)
        save_once(path,encoded(dict(task=alt['id'],parent=parent['id'],source_sha256=pin,units=job['units'],admission_sha256=a['hash'])))
        print(job['units'],alt['id'],enqueue_on_idle_four(c,alt['id'],pool_hosts={'GPU4-3090':worker.split(':')[0]}));return


if __name__=='__main__':
    with (ROOT/'prepare_direct_ci_batches.py').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
