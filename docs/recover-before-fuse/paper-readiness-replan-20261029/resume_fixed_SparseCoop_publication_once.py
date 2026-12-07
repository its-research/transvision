"""Prepared client-keyword repair; requires an actual new same-Task grant.

No Task creation, enqueue, worker change or model execution. Linux only.
"""
import argparse
import datetime
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform

API='http://10.100.35.118:8008'
FILES='http://10.100.34.118:8081'
TASK='2ade728d9d6041d48e78c0bb28d008ac'
PACKAGE=Path('/home/lbin/rbf-fourcard-loader-path-fixed-package-preparation-20261104/tools/four-card-runtime-components.tar.gz')
SHA='28ad027a66227e255def53e97378cd4cba98ec7202c2a0f62d219e985d1b1e29'
SIZE=10824
SCOPE='same SparseCoop fixed software publication Task first actual upload after unsupported keyword; once'


def need(ok,message):
    if not ok:
        raise ValueError(message)


def authorize(g):
    need(g.get('approved') is True and g.get('scope')==SCOPE,'actual repair grant required')
    for k,v in dict(task_id=TASK,package_sha256=SHA,package_bytes=SIZE,API=API,FILES=FILES).items():
        need(g.get(k)==v,'exact same-Task repair binding: '+k)
    need(type(g.get('human_approval_text')) is str and g['human_approval_text'].strip(),'actual human reply')


def main():
    need(platform.system()=='Linux','no Mac SHA or SDK upload')
    ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    authorize(json.loads(a.authorization.read_bytes()))
    need(PACKAGE.is_file() and not PACKAGE.is_symlink(),'ordinary exact package')
    raw=PACKAGE.read_bytes();need(len(raw)==SIZE and hashlib.sha256(raw).hexdigest()==SHA,'full unchanged package SHA')
    failed=json.loads(Path('/home/lbin/rbf-fourcard-fixed-software-publication-once-20261104/publication.json').read_bytes())
    need(failed['task_id']==TASK and failed['stage']=='failed_preserve_same_attempt' and failed['error_type']=='TypeError' and 'auto_delete_file' in failed['error'],'specific pre-upload client failure')
    os.environ['CLEARML_FILES_HOST']=FILES
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    need(Session.get_api_server_host()==API and Session.get_files_server_host()==FILES,'original hosts')
    inspect.signature(Task.upload_artifact).bind(None,'four-card-runtime-components.tar.gz',artifact_object=str(PACKAGE),wait_on_upload=True,delete_after_upload=False,retries=0)
    task=Task.get_task(task_id=TASK);task.reload()
    need(task.id==TASK and str(task.status)=='in_progress','same unreset publication Task')
    need(not task.artifacts,'no partial or prior artifact may be overwritten')
    need(not task.data.script.diff and not task.data.script.repository,'publisher script must remain empty')
    a.output.mkdir()
    r=dict(task_id=TASK,package_sha256=SHA,package_bytes=SIZE,stage='upload_requested',
           started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),new_Task_created=False,
           software_Task_submitted=False,model_executed=False,automatic_retry=False)
    def save():
        (a.output/'same-task-upload.json').write_text(json.dumps(r,indent=2)+'\n')
    save()
    try:
        task.upload_artifact('four-card-runtime-components.tar.gz',artifact_object=str(PACKAGE),wait_on_upload=True,delete_after_upload=False,retries=0)
        task.reload();asset=task.artifacts['four-card-runtime-components.tar.gz']
        need(asset.hash==SHA and asset.size==SIZE and asset.url.startswith(FILES+'/'),'exact registration')
        digest=hashlib.sha256();count=0
        with requests.get(asset.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
            response.raise_for_status();need(response.status_code==200,'exact HTTP status')
            response.raw.decode_content=False
            for b in iter(lambda:response.raw.read(1024**2),b''):
                count+=len(b);need(count<=SIZE,'oversize');digest.update(b)
        need(count==SIZE and digest.hexdigest()==SHA,'full HTTP SHA readback')
        task.mark_completed();task.reload()
        need(str(task.status)=='completed' and task.artifacts['four-card-runtime-components.tar.gz'].hash==SHA,'stable completed publication')
        r.update(stage='completed',url=asset.url,full_HTTP_SHA_readback=True)
    except BaseException as exc:
        r.update(stage='failed_preserve_same_attempt',error_type=type(exc).__name__,error=str(exc));raise
    finally:
        r['finished_UTC']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
    print(json.dumps(r))


if __name__=='__main__':
    main()
