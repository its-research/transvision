from pathlib import Path
import argparse,datetime,fcntl,hashlib,json,time,importlib.util
P=Path(__file__).resolve().parent
SPECS={
 '3090':{'worker':'10.100.34.27-3090:gpu0,1,2,3,4,5,6,7','host_prefix':'10.100.34.27-3090','devices':list(range(8)),'model':'3090','queue':'f599c282a8a848d1a0c8d47519a679c3','queues':['f599c282a8a848d1a0c8d47519a679c3','a42b106a00ce4ac09a42454df7541e89'],'requirements':{'CPUs':4,'RAM_bytes':32*1024**3,'work_free_bytes':700*1024**3,'root_free_bytes':0}},
 '5090':{'worker':'10.100.34.130-5090:gpu4,5,6,7','host_prefix':'10.100.34.130-5090','devices':[4,5,6,7],'model':'5090','queue':'5a84454c072349069e7b61af38637c6d','queues':[],'requirements':{'CPUs':32,'RAM_bytes':64*1024**3,'work_free_bytes':112335929331,'root_free_bytes':474870010671,'GPU_memory_bytes':39*1024**3}}
}
def guard(rows,spec):
    now=datetime.datetime.now(datetime.timezone.utc);selected=set(spec['devices']);own=False;host=[]
    for w in rows:
        if not w['id'].startswith(spec['host_prefix']+':gpu'):continue
        assert 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<120
        devices={int(x) for x in w['id'].split(':gpu')[1].split(',')};owner=w.get('task');tid=owner.get('id') if isinstance(owner,dict) else owner
        assert not (tid and selected.intersection(devices)), 'Selected hardware occupied: '+w['id']
        if w['id']==spec['worker']:own=True
        host.append({'worker':w['id'],'task':tid,'devices':sorted(devices)})
    assert own and len(host)==3
    return host

def main():
    ap=argparse.ArgumentParser();ap.add_argument('route',choices=SPECS);a=ap.parse_args();spec=SPECS[a.route]
    source=(P/'readonly_resource_probe.py').read_text();digest=hashlib.sha256(source.encode()).hexdigest()
    from clearml import Task
    from clearml.backend_api.session import Session
    s=Session()
    def api(service,action,payload):
        r=s.send_request(service,action,json=payload);r.raise_for_status();b=r.json();assert b['meta']['result_code']==200;return b['data']
    record=P/(a.route+'-resource-probe-submission.json')
    with (P/(a.route+'-dispatch.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not record.exists(),'No duplicate or automatic retry'
        first=guard(api('workers','get_all',{'last_seen':120})['workers'],spec)
        queues=api('queues','get_all',{})['queues']
        hostworkers=[w for w in api('workers','get_all',{'last_seen':120})['workers'] if w['id'].startswith(spec['host_prefix']+':gpu')]
        qids={q['id'] for w in hostworkers for q in w.get('queues',[])}
        assert all(not q.get('entries') for q in queues if q['id'] in qids)
        time.sleep(2);second=guard(api('workers','get_all',{'last_seen':120})['workers'],spec)
        parent=Task.get_task(task_id='5a0b6707277c41d592382e9858ea3e76');assert str(parent.status)=='completed'
        state={'at':datetime.datetime.now().astimezone().isoformat(),'human_authorization':['使用3090整机','以及5090后四卡'],'route':a.route,'spec':spec,'source_sha256':digest,'stage':'create_requested','task_id':None,'resource_snapshots':[first,second],'numeric_execution':False,'automatic_retry':False,'existing_tasks_modified':False}
        def save():record.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
        with record.open('x') as f:json.dump(state,f,ensure_ascii=False,indent=2)
        task=Task.clone(source_task=parent,name='RBF '+a.route+' authorized route readonly resource inventory 20261028')
        state.update(task_id=task.id,stage='created');save()
        script=parent.data.script.to_dict();script.update(repository='',entry_point='readonly_resource_probe.py',working_dir='.',diff=source)
        api('tasks','edit',{'task':task.id,'script':script});task.set_parameters({'General/admission_spec':json.dumps(spec,sort_keys=True),'General/entry_sha256':digest})
        task.set_tags(['resource-inventory','CPU-readonly','no-model','no-GPU-kernel','one-shot']);task.output_uri='http://10.100.34.118:8081';task.reload()
        assert task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container']
        guard(api('workers','get_all',{'last_seen':120})['workers'],spec)
        state['stage']='enqueue_requested';save();Task.enqueue(task,queue_id=spec['queue']);task.reload();state.update(stage='submitted',status=str(task.status));save()
        print(json.dumps({'route':a.route,'task':task.id,'status':str(task.status),'numeric_execution':False}),flush=True)
if __name__=='__main__':main()
