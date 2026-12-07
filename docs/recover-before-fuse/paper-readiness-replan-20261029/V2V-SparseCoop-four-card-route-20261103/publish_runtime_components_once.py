"""Linux single publication with full HTTP readback; actual scoped grant needed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

API='http://10.100.35.118:8008'
FILES='http://10.100.34.118:8081'
PACKAGE_SHA='862f14c5dcb8e40de0bb63030c0d5e9dbb78e5bf3fdb798e976a2045f6a40c94'
PACKAGE_BYTES=10795
NAME='SparseCoop four-card original-runtime software component publication once 20261104'
PARENT='49b7ee412456475d9514b7f78ccbada6'


def need(ok,message):
    if not ok:
        raise ValueError(message)


def authorize(grant):
    need(grant.get('approved') is True and grant.get('publish_component_package') is True,
         'actual specific package publication approval required')
    need(grant.get('scope')=='four-card original-runtime software components once; no model or training'
         and grant.get('package_sha256')==PACKAGE_SHA and grant.get('API')==API and grant.get('FILES')==FILES,
         'exact package, purpose and destination grant')
    need(type(grant.get('human_approval_text')) is str and bool(grant['human_approval_text'].strip()),
         'actual human approval text, not an automation continuation')


def main():
    need(platform.system()=='Linux','Linux only; no Mac SHA processing')
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization',type=Path,required=True)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--execution-root',type=Path,required=True)
    parser.add_argument('--execute-authorized-once',action='store_true')
    args=parser.parse_args();need(args.execute_authorized_once,'explicit once flag')
    grant=json.loads(args.authorization.read_bytes());authorize(grant)
    need(args.package.is_file() and not args.package.is_symlink(),'ordinary fixed software package')
    data=args.package.read_bytes()
    need(len(data)==PACKAGE_BYTES and hashlib.sha256(data).hexdigest()==PACKAGE_SHA,'exact full prepared package')
    os.environ['CLEARML_FILES_HOST']=FILES
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    need(Session.get_api_server_host()==API and Session.get_files_server_host()==FILES,'original service hosts')
    parent=Task.get_task(task_id=PARENT)
    need(not Task.get_tasks(project_name=parent.get_project_name(),task_name='^'+NAME+'$'),
         'any prior publication attempt must be preserved without retry')
    args.execution_root.mkdir(exist_ok=True)
    with (args.execution_root/'publication-once-claim.json').open('x') as stream:
        json.dump(dict(package_sha256=PACKAGE_SHA,authorization_sha256=hashlib.sha256(args.authorization.read_bytes()).hexdigest(),
                       automatic_retry=False),stream,indent=2)
    state=dict(package_bytes=PACKAGE_BYTES,package_sha256=PACKAGE_SHA,stage='create_requested',
               automatic_retry=False,model_executed=False)
    def save():
        (args.execution_root/'publication.json').write_text(json.dumps(state,indent=2)+'\n')
    save();task=None
    try:
        task=Task.create(project_name=parent.get_project_name(),task_name=NAME,
                         task_type=Task.TaskTypes.data_processing,repo='',script=None,
                         detect_repository=False,packages=False,add_task_init_call=False)
        state.update(task_id=task.id,stage='created');save()
        # Explicitly empty publisher script; do not auto-publish surrounding worktree.
        response=Session().send_request('tasks','edit',json={'task':task.id,'script':{
            'repository':'','working_dir':'.','entry_point':'','diff':''}})
        response.raise_for_status()
        task.reload()
        need(not task.data.script.diff and not task.data.script.repository,'empty publisher source boundary')
        task.output_uri=FILES;task.mark_started()
        task.upload_artifact('four-card-runtime-components.tar.gz',artifact_object=str(args.package),
                             wait_on_upload=True,auto_delete_file=False)
        task.reload();asset=task.artifacts['four-card-runtime-components.tar.gz']
        need(asset.size==PACKAGE_BYTES and asset.hash==PACKAGE_SHA and asset.url.startswith(FILES+'/'),
             'registered exact publication')
        digest=hashlib.sha256();count=0
        with requests.get(asset.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          stream=True,allow_redirects=False,timeout=(15,120)) as result:
            result.raise_for_status();need(result.status_code==200,'exact readback HTTP status')
            result.raw.decode_content=False
            for block in iter(lambda:result.raw.read(1024**2),b''):
                count+=len(block);need(count<=PACKAGE_BYTES,'readback oversize');digest.update(block)
        need(count==PACKAGE_BYTES and digest.hexdigest()==PACKAGE_SHA,'complete HTTP publication SHA readback')
        task.mark_completed();task.reload()
        need(str(task.status)=='completed','publication terminal completion')
        need(task.artifacts['four-card-runtime-components.tar.gz'].url==asset.url and
             task.artifacts['four-card-runtime-components.tar.gz'].hash==PACKAGE_SHA,'final registered source stable')
        state.update(stage='completed',full_HTTP_SHA_readback=True,url=asset.url);save()
    except BaseException as exc:
        state.update(stage='failed_preserve_same_attempt',error_type=type(exc).__name__,error=str(exc));save()
        # Do not retry upload, replace a task, or erase partial publication evidence.
        raise
    print(json.dumps(state))


if __name__=='__main__':main()
