"""Prepared one-shot four-card CPU report preservation; exact new-source grant."""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform

API='http://10.100.35.118:8008'
FILES='http://10.100.34.118:8081'
PARENT='49b7ee412456475d9514b7f78ccbada6'
SOURCE='f9ced78dbacc411e8c8533effdb52f41'
SOURCE_SHA='560647548fc63826ff4cb803a0aa80ccfc6a755dccdb2480559cf001b39a20f8'
NAME='SparseCoop failed software owned-small-report preservation once 20261104'
TOOLS=Path('/home/lbin/rbf-fourcard-loader-path-fixed-package-preparation-20261104/tools')


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(p):
    need(p.is_file() and not p.is_symlink(),'ordinary fixed source')
    return hashlib.sha256(p.read_bytes()).hexdigest()


def authorize(g,source_sha):
    need(g.get('approved') is True and g.get('scope')=='failed SparseCoop owned small report preservation once; no matrix or model retry','actual preservation grant')
    for k,v in dict(API=API,FILES=FILES,source_task=SOURCE,entry_sha256=source_sha).items():
        need(g.get(k)==v,'specific source/destination grant: '+k)
    need(type(g.get('human_approval_text')) is str and g['human_approval_text'].strip(),'actual human reply')


def main():
    need(platform.system()=='Linux','no Mac SHA or publication')
    p=argparse.ArgumentParser();p.add_argument('--entry',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source_sha=sha(a.entry);g=json.loads(a.authorization.read_bytes());authorize(g,source_sha)
    guard_path=TOOLS/'four_card_queue_guard.py';need(sha(guard_path)=='353f3f2167d498e0b9feacd047d3d03118e3d8efcba82c5317f0aee5049c9b27','queue guard source')
    bindings=TOOLS/'candidate-worker-bindings.json';need(sha(bindings)=='5efa477751f1b5ddd7581e3c0efca8ea509f40335990a07e4e04be93f1c7521c','worker binding source')
    spec=importlib.util.spec_from_file_location('guard',guard_path);guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
    os.environ['CLEARML_FILES_HOST']=FILES
    from clearml import Task
    from clearml.backend_api.session import Session
    need(Session.get_api_server_host()==API and Session.get_files_server_host()==FILES,'original hosts')
    def api(service,action,body):
        r=Session().send_request(service,action,json=body);r.raise_for_status();return r.json()['data']
    def resources():
        return guard.candidates(api('workers','get_all',{})['workers'],api('queues','get_all',{'id':[guard.Q4,guard.Q8]})['queues'],datetime.datetime.now(datetime.timezone.utc))
    old=Task.get_task(task_id=SOURCE);old.reload()
    need(str(old.status)=='failed' and not old.artifacts and hashlib.sha256(old.data.script.diff.encode()).hexdigest()==SOURCE_SHA,'exact failed source remains unchanged')
    parent=Task.get_task(task_id=PARENT);parent.reload();need(str(parent.status)=='completed','original container parent')
    need(not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+NAME+'$'),'prior preservation attempt may not be overwritten')
    observation=resources();container=parent.data.to_dict()['container'];source=a.entry.read_text()
    a.output.mkdir()
    state=dict(stage='create_requested',source_task=SOURCE,entry_sha256=source_sha,resources=observation,
               original_failed_Task_modified=False,software_matrix_retried=False,model_executed=False,automatic_retry=False)
    def save():
        (a.output/'submission.json').write_text(json.dumps(state,indent=2)+'\n')
    save()
    try:
        task=Task.clone(source_task=parent,name=NAME);state.update(stage='created',task_id=task.id);save()
        task.output_uri=FILES;script=copy.deepcopy(parent.data.script.to_dict())
        script.update(repository='',working_dir='.',entry_point=a.entry.name,diff=source)
        api('tasks','edit',{'task':task.id,'script':script})
        task.set_parameters({'General/preserve_failed_software_reports_once_authorized':'yes','General/candidate_bindings_json':bindings.read_text()})
        task.reload();need(task.data.script.diff==source and task.data.to_dict()['container']==container,'exact fixed source/container')
        state.update(stage='enqueue_requested',resources=resources());save()
        Task.enqueue(task,queue_id=guard.Q4);task.reload();state.update(stage='submitted',status=str(task.status));save()
    except BaseException as exc:
        state.update(stage='failed_preserve_same_attempt',error_type=type(exc).__name__,error=str(exc));save();raise
    print(json.dumps(state))


if __name__=='__main__':
    main()
