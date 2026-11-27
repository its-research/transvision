"""Explicitly granted publication, then one idle-host diagnostic; no automatic retries."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from single_event_common import require, sha, verify, verify_authorization

HERE=Path(__file__).resolve().parent
PARENT='d730774aadd849879a2f3e8244f87f2b'
Q4='fba9d89ec29e485a9f35df12dd7639ad'
Q8='9f096a047a6c426fae3650186aebd8ff'
HALVES={'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
EXPECTED=HALVES|{'ubuntu26-2:gpu0,1,2,3,4,5,6,7'}


def worker_gate(workers,now):
    own={w['id']:w for w in workers if w['id'].startswith('ubuntu26-2:')}
    require(set(own)==EXPECTED,'missing or unexpected physical worker view')
    for worker in own.values():
        when=datetime.datetime.fromisoformat(worker['last_activity_time'].replace('Z','+00:00'))
        require(0<=(now-when).total_seconds()<180,'stale physical worker evidence')
        require(not worker.get('task'),'preserve live jobs on overlapping physical GPUs')
    consumers={w['id'] for w in workers if any(q['id']==Q4 for q in w.get('queues',[]))}
    require(consumers==HALVES,'four-card queue consumers differ')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['publish','dispatch'])
    p.add_argument('--explicit-single-event-grant',action='store_true',required=True)
    args=p.parse_args()
    require(not __import__('sys').flags.optimize,'assertions must remain enabled')
    prep=json.loads((HERE/'single-event-release-readiness.json').read_bytes())
    contract_sha=prep['contract']['sha256']
    grant=json.loads((HERE/'single-event-specific-authorization.json').read_bytes())
    verify_authorization(grant,contract_sha)
    require(grant.get('package_sha256')==prep['package']['sha256'] and
            grant.get('package_bytes')==prep['package']['bytes'] and
            grant.get('destination')=='http://10.100.34.118:8081' and
            grant.get('publication_once') is True and grant.get('execution_once') is True,
            'specific package/one-execution authority differs')
    for name,pin in prep['helpers'].items(): verify(HERE/name,pin)
    verify(HERE/'single-event-contract.json',prep['contract'])
    verify(HERE/'single-event-candidate.tar.gz',prep['package'])
    os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    def api(service,action,body):
        r=Session().send_request(service,action,json=body);r.raise_for_status();j=r.json()
        require(j['meta']['result_code']==200,'ClearML API failed');return j['data']
    record=HERE/('single-event-'+args.action+'-once.json')
    with (HERE/('single-event-'+args.action+'-once.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not record.exists(),'existing attempt preserved; no automatic retry')
        if args.action=='dispatch':
            published=json.loads((HERE/'single-event-publish-once.json').read_bytes())
            require(published['stage']=='completed' and published['full_SHA_readback_passed'] is True,'publication not verified')
            publisher=Task.get_task(task_id=published['task_id']);publisher.reload()
            require(str(publisher.status)=='completed','publisher not completed')
            artifact=publisher.artifacts['single-event-candidate']
            require(artifact.size==prep['package']['bytes'] and artifact.hash==prep['package']['sha256'],
                    'registered candidate differs')
            workers=api('workers','get_all',{})['workers']
            worker_gate(workers,datetime.datetime.now(datetime.timezone.utc))
            for queue in (Q4,Q8):
                require(not api('queues','get_by_id',{'queue':queue})['queue'].get('entries'),'preserve queued work')
            parent=Task.get_task(task_id=PARENT);parent.reload()
            require(str(parent.status)=='failed','original failed task must remain preserved')
            require(parent.data.to_dict()['container']['image']==json.loads((HERE/'single-event-contract.json').read_bytes())['container_image'],
                    'original frozen container identity differs')
        state=dict(stage='create_requested',task_id=None,action=args.action,
            started_at=datetime.datetime.now().astimezone().isoformat(),contract_sha256=contract_sha,
            package=prep['package'],automatic_retry=False,full81_accepted=False)
        def save(): record.write_text(json.dumps(state,indent=2)+'\n')
        save()
        try:
            if args.action=='publish':
                task=Task.create(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                    task_name='V2V unit5 single failed transaction diagnostic source publication once 20261029',
                    task_type=Task.TaskTypes.data_processing)
                state['task_id']=task.id;save();task.output_uri='http://10.100.34.118:8081';task.mark_started()
                task.upload_artifact('single-event-candidate',artifact_object=str(HERE/'single-event-candidate.tar.gz'),wait_on_upload=True)
                task.reload();artifact=task.artifacts['single-event-candidate']
                require(artifact.hash==prep['package']['sha256'] and artifact.size==prep['package']['bytes'],'registered publication differs')
                u=urlsplit(artifact.url);require(u.scheme=='http' and u.hostname=='10.100.34.118' and u.port==8081,'publication host differs')
                state.update(stage='published_readback_pending',url=artifact.url);save()
                h=hashlib.sha256();count=0
                with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                                  stream=True,allow_redirects=False,timeout=(15,120)) as response:
                    response.raise_for_status();response.raw.decode_content=False
                    for block in iter(lambda:response.raw.read(1048576),b''):h.update(block);count+=len(block)
                require(count==artifact.size and h.hexdigest()==artifact.hash,'publication full readback differs')
                task.mark_completed();task.reload();require(str(task.status)=='completed','publication terminal not completed')
                state.update(stage='completed',full_SHA_readback_passed=True,finished_at=datetime.datetime.now().astimezone().isoformat());save()
            else:
                task=Task.clone(source_task=parent,name='V2V unit5 original failed transaction272 capacity observation once 20261029')
                state['task_id']=task.id;save()
                source=(HERE/'single-event-remote-loader.py').read_text()
                script=parent.data.script.to_dict();script.update(repository='',working_dir='.',entry_point='single_event_loader.py',diff=source)
                api('tasks','edit',{'task':task.id,'script':script})
                task.set_parameters({'General/single_event_publication_task':publisher.id,
                                     'General/single_event_authorization':json.dumps(grant,sort_keys=True)})
                task.output_uri='http://10.100.34.118:8081';task.reload()
                require(task.data.script.diff==source and task.data.to_dict()['container']==parent.data.to_dict()['container'],
                        'submitted source/container differs')
                state.update(stage='enqueue_requested',queue=Q4,allowed_workers=sorted(HALVES),actual_container_admitted=False);save()
                Task.enqueue(task,queue_id=Q4);task.reload();state.update(stage='submitted',status=str(task.status));save()
            print(json.dumps(state))
        except BaseException as error:
            state.update(stage='failed_preserve_no_retry',error=repr(error));save();raise


if __name__=='__main__': main()
