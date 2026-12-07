"""Unexecuted Linux single-attempt dispatcher; explicit scoped grant required.

No authorization template or goal continuation is an approval. Never retries,
stops, modifies, or preempts any existing workload or worker configuration.
"""
import argparse
import copy
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform

API = 'http://10.100.35.118:8008'
FILES = 'http://10.100.34.118:8081'
PARENT = '49b7ee412456475d9514b7f78ccbada6'
NAME = 'SparseCoop four physical card original runtime software components once 20261104'
BOOTSTRAP_SHA = '1359d4586e454045f1ba74f7d6404941f2ad86eea95a6076db222bc6e3b5f525'
GUARD_SHA = '353f3f2167d498e0b9feacd047d3d03118e3d8efcba82c5317f0aee5049c9b27'
PACKAGE_SHA = '862f14c5dcb8e40de0bb63030c0d5e9dbb78e5bf3fdb798e976a2045f6a40c94'
READER_SHA = '22e6dd8e3c20dda70722200a2759f2330b26bb14f1dc09884cb3431f9267a43c'
SCOPE = 'four-card original-runtime software components once; no model or training'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    need(path.is_file() and not path.is_symlink(), 'ordinary prepared source')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def authorize(grant, bindings_sha):
    need(grant.get('approved') is True and grant.get('scope') == SCOPE,
         'explicit software publication and single execution approval required')
    for field, expected in [('API',API),('FILES',FILES),('bootstrap_sha256',BOOTSTRAP_SHA),
                            ('package_sha256',PACKAGE_SHA),('reader_sha256',READER_SHA),
                            ('candidate_bindings_sha256',bindings_sha)]:
        need(grant.get(field) == expected, 'specific approval binding: '+field)
    need(type(grant.get('human_approval_text')) is str and bool(grant['human_approval_text'].strip()),
         'actual approval text must be recorded, never inferred from automation')


def main():
    need(platform.system() == 'Linux', 'Linux only; no Mac source SHA work')
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--authorization',type=Path,required=True)
    parser.add_argument('--publication-task',required=True)
    parser.add_argument('--execution-root',type=Path,required=True)
    parser.add_argument('--execute-authorized-once',action='store_true')
    args=parser.parse_args()
    need(args.execute_authorized_once,'explicit once execution flag required')
    root=args.root.resolve(strict=True)
    bootstrap=root/'original_runtime_components_bootstrap.py'
    guard_file=root/'four_card_queue_guard.py'
    binding_file=root/'candidate-worker-bindings.json'
    need(sha(bootstrap)==BOOTSTRAP_SHA and sha(guard_file)==GUARD_SHA and
         sha(root/'four-card-runtime-components.tar.gz')==PACKAGE_SHA and
         sha(root/'verify_runtime_component_outputs.py')==READER_SHA,'all prepared source identities')
    grant=json.loads(args.authorization.read_bytes())
    authorize(grant,sha(binding_file))
    need(grant.get('publication_task')==args.publication_task,'specific already published task')
    def module(name,path):
        spec=importlib.util.spec_from_file_location(name,path)
        value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
    guard=module('guard',guard_file)
    entry=module('entry',bootstrap)
    bindings=binding_file.read_text()
    for worker in entry.WORKERS:entry.select_worker_binding(worker,bindings)
    os.environ['CLEARML_FILES_HOST']=FILES
    from clearml import Task
    from clearml.backend_api.session import Session
    need(Session.get_api_server_host()==API and Session.get_files_server_host()==FILES,'original service hosts')
    def api(service,action,body):
        response=Session().send_request(service,action,json=body);response.raise_for_status();return response.json()['data']
    def resources():
        return guard.candidates(api('workers','get_all',{})['workers'],
            api('queues','get_all',{'id':[guard.Q4,guard.Q8]})['queues'],
            datetime.datetime.now(datetime.timezone.utc))
    publisher=Task.get_task(task_id=args.publication_task);publisher.reload()
    need(str(publisher.status) in ('completed','published','closed'),'publication terminal')
    asset=publisher.artifacts['four-card-runtime-components.tar.gz']
    need(asset.hash==PACKAGE_SHA and asset.size==10795,'registered component package')
    parent=Task.get_task(task_id=PARENT);parent.reload()
    need(str(parent.status)=='completed','original runtime container parent terminal')
    container=parent.data.to_dict()['container']
    need(not any(option in container.get('arguments','') for option in ('--gpus','--cpus','--memory')),
         'do not override agent GPU allocation or introduce resource caps')
    need(not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+NAME+'$'),
         'preserve any previous attempt with same identity')
    source=bootstrap.read_text()
    compile(source,bootstrap.name,'exec')
    observation=resources()
    args.execution_root.mkdir(exist_ok=True)
    with (args.execution_root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(not (args.execution_root/'once-claim.json').exists(),'single attempt already consumed')
        write_new(args.execution_root/'once-claim.json',dict(scope=SCOPE,authorization_sha256=sha(args.authorization),
                  bootstrap_sha256=BOOTSTRAP_SHA,automatic_retry=False))
        state=dict(scope=SCOPE,stage='create_requested',resources=observation,
                   candidate_bindings=json.loads(bindings),bootstrap_sha256=BOOTSTRAP_SHA,
                   package_sha256=PACKAGE_SHA,reader_sha256=READER_SHA,publication_task=args.publication_task,
                   original_container=container,source_parent_task=PARENT,
                   teacher_modified=False,model_executed=False,automatic_retry=False)
        def save():
            (args.execution_root/'submission.json').write_text(json.dumps(state,indent=2)+'\n')
        save()
        try:
            task=Task.clone(source_task=parent,name=NAME)
            state.update(task_id=task.id,stage='created');save()
            task.output_uri=FILES
            script=copy.deepcopy(parent.data.script.to_dict())
            script.update(repository='',working_dir='.',entry_point=bootstrap.name,diff=source)
            api('tasks','edit',{'task':task.id,'script':script})
            task.set_parameters({'General/four_card_component_once_authorized':'yes',
                                 'General/components_publication_task':args.publication_task,
                                 'General/candidate_bindings_json':bindings})
            task.reload()
            need(task.data.script.diff==source and task.data.to_dict()['container']==container,
                 'exact new entry and original container preserved')
            state['resources']=resources()
            state['stage']='enqueue_requested';save()
            Task.enqueue(task,queue_id=guard.Q4)
            task.reload();state.update(stage='submitted',status=str(task.status));save()
        except BaseException as exc:
            state.update(stage='failed_preserve_same_attempt',error_type=type(exc).__name__,error=str(exc));save()
            raise
        print(json.dumps(state))


if __name__=='__main__':main()
