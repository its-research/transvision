"""Authorized probe then production, each at most once. No implicit retries."""
from pathlib import Path
import argparse,datetime,json,hashlib,copy,os
from unit6_release_gate import P,PINS,authority,sha,save,now
QUEUE='fba9d89ec29e485a9f35df12dd7639ad'
WHOLE_QUEUE='9f096a047a6c426fae3650186aebd8ff'
WHOLE='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
GROUPS={'ubuntu26-2:gpu0,1,2,3':set(range(4)), 'ubuntu26-2:gpu4,5,6,7':set(range(4,8)),WHOLE:set(range(8))}
PARENT='54b3b6d665554376acc7bfeee2b72f26'
PREDECESSOR=Path('/Volumes/Data/test/recover-before-fuse/V2V-first-five-complete-case-readback-20261027T2158/five-complete-cases-terminal-readback.json')
PREDECESSOR_SHA='51e7e94db7b6d21af0503706d8213472efb4940e3f04c8969d0b5407a3c4d097'
def resources(api):
    ws=api('workers','get_all',{})['workers'];selected=[w for w in ws if w['id'] in GROUPS]
    assert {w['id'] for w in selected}==set(GROUPS)
    current=datetime.datetime.now(datetime.timezone.utc)
    assert all(0<=(current-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<90 for w in selected)
    eligible=[w['id'] for w in selected if w['id']!=WHOLE and not w.get('task') and not any(x.get('task') and GROUPS[w['id']]&GROUPS[x['id']] for x in selected)]
    assert eligible,'No physically non-overlapping idle ubuntu26-2 four-card group'
    consumers={w['id'] for w in ws if any(q['id']==QUEUE for q in w.get('queues',[]))}
    assert consumers==set(GROUPS)-{WHOLE},'Unexpected four-card queue consumer'
    queues=api('queues','get_all',{'id':[QUEUE,WHOLE_QUEUE]})['queues']
    assert {q['id'] for q in queues}=={QUEUE,WHOLE_QUEUE} and all(not q.get('entries') for q in queues)
    return dict(at=current.isoformat(),eligible_workers=eligible,physical_intersection_verified=True,both_queues_empty=True,workers=[dict(id=w['id'],task=w.get('task')) for w in selected])

def original_predecessor():
    assert sha(PREDECESSOR)==PREDECESSOR_SHA
    r=json.loads(PREDECESSOR.read_bytes())
    assert r['observed_pipeline_exit_code']==0 and r['counts']['cases']==5 and not r['full81_accepted']

def fresh_probe(Task):
    from collect_four_card_probe_once import main as collect
    r=collect()
    assert r['status']=='completed' and r['full_SHA_readback_verified'] and r['physical_GPU_set_verified'] and r['all_resource_floors_passed']
    elapsed=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(r['resources']['at'])).total_seconds()
    assert 0<=elapsed<900,'Resource sample absent, future, or stale'
    s=json.loads((P/'readonly-four-card-resource-probe-submission.json').read_bytes())
    assert r['task_id']==s['task_id'] and s['unit_index']==6 and s['source_sha256']==PINS['readonly_four_gpu_resources.py']
    task=Task.get_task(task_id=s['task_id']);task.reload()
    assert str(task.status)=='completed' and hashlib.sha256(task.data.script.diff.encode()).hexdigest()==s['source_sha256']
    return r

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['probe','production'],required=True);ap.add_argument('--execute-authorized-once',action='store_true');a=ap.parse_args()
    assert a.execute_authorized_once,'Explicit once-execution flag required'
    grant=authority();original_predecessor()
    # Authority and all source checks precede every network import and call.
    os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    assert Session.get_api_server_host()=='http://10.100.35.118:8008'
    assert Session.get_files_server_host()=='http://10.100.34.118:8081'
    def api(s,act,body):
        r=Session().send_request(s,act,json=body);r.raise_for_status();return r.json()['data']
    stage=a.stage
    submission=P/('readonly-four-card-resource-probe-submission.json' if stage=='probe' else 'unit6-submission.json')
    assert not submission.exists() and not (P/(stage+'-execution-once.json')).exists()
    admitted=fresh_probe(Task) if stage=='production' else None
    observed=resources(api)
    if admitted:assert admitted['resources']['worker'] in observed['eligible_workers']
    prior=Task.get_task(task_id=PARENT);prior.reload();assert str(prior.status)=='completed'
    container=prior.data.to_dict()['container'];args=container.get('arguments','')
    assert all(x not in args for x in ['--gpus','--cpus','--memory'])
    source_name='readonly_four_gpu_resources.py' if stage=='probe' else 'unit6-qualified-output-prefilter-bootstrap.py'
    src=(P/source_name).read_text();assert hashlib.sha256(src.encode()).hexdigest()==PINS[source_name];compile(src,source_name,'exec')
    name='V2V original complete unit6 '+stage+' first once ubuntu26-2 20261030'
    assert not Task.get_tasks(project_name=prior.get_project_name(),task_name='^'+name+'$')
    claim=P/(stage+'-execution-once.json')
    save(claim,dict(at=now(),stage=stage,unit_index=6,source_sha256=PINS[source_name],authorization_sha256=sha(P/'specific-unit6-first-once-authorization.json'),automatic_retry=False))
    state=dict(at=now(),status='create_requested',unit_index=6,source_sha256=PINS[source_name],resources=observed,teacher_modified=False,automatic_retry=False)
    save(submission,state)
    def update():submission.write_text(json.dumps(state,indent=2)+'\n')
    try:
        t=Task.clone(source_task=prior,name=name);t.output_uri='http://10.100.34.118:8081';state.update(task_id=t.id,status='created');update()
        script=copy.deepcopy(prior.data.script.to_dict());script.update(repository='',entry_point=source_name,working_dir='.',diff=src)
        api('tasks','edit',{'task':t.id,'script':script});t.set_parameters({});t.set_tags(['V2V','unit6','first-attempt','original-budget',stage]);t.reload()
        assert t.data.script.diff==src and t.data.to_dict()['container']==container
        assert t.output_uri=='http://10.100.34.118:8081'
        state['resources']=resources(api)
        if admitted:
            age=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(admitted['resources']['at'])).total_seconds()
            assert 0<=age<900 and admitted['resources']['worker'] in state['resources']['eligible_workers']
        state['status']='enqueue_requested';update();Task.enqueue(t,queue_id=QUEUE);t.reload();state['status']=str(t.status);update()
    except BaseException:
        state['failure_preserved_no_retry']=True;update();raise
    print(json.dumps(state))
if __name__=='__main__':main()
