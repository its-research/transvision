"""Linux complete SHA readback of the one authorized file-preservation Task."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform

TASK='fa6a9c1669c242fba4802a941495e62e'
SOURCE='f9ced78dbacc411e8c8533effdb52f41'
ENTRY='3458ba03ef8a5fb307f5f208f679a2c83d0fd014efc23b30a7fd3f5bb43fa5aa'
FILES='http://10.100.34.118:8081'


def need(ok,message):
    if not ok:
        raise ValueError(message)


def safe_name(name):
    if name=='preserved-source-binding.json':return name
    need(name.startswith('preserved/'),'preservation prefix only')
    value=name[len('preserved/'):];p=PurePosixPath(value)
    need(value and not p.is_absolute() and '..' not in p.parts and '\\' not in value and str(p)==value,'safe output path')
    return 'source/'+value


def snap(task):
    task.reload()
    need(task.id==TASK and str(task.status) in ('completed','failed','stopped'),'terminal exact preservation Task')
    need(hashlib.sha256(task.data.script.diff.encode()).hexdigest()==ENTRY,'actual preservation entry SHA')
    need(task.data.last_worker in ('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'),'actual four-card worker')
    need(task.get_parameters()['General/preserve_failed_software_reports_once_authorized']=='yes','scoped parameters')
    records={}
    for name,a in task.artifacts.items():
        safe_name(name);need(a.url.startswith(FILES+'/'),'original destination')
        need(type(a.size) is int and 0<=a.size<=16*1024**2 and len(a.hash)==64,'bounded full registered SHA')
        records[name]=dict(url=a.url,bytes=a.size,sha256=a.hash)
    need(0<len(records)<=14 and sum(v['bytes'] for v in records.values())<=65*1024**2,'complete bounded set')
    return dict(task_id=task.id,status=str(task.status),worker=task.data.last_worker,entry_sha256=ENTRY,artifacts=records)


def main():
    need(platform.system()=='Linux','no Mac computation')
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    os.environ['CLEARML_FILES_HOST']=FILES
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task=Task.get_task(task_id=TASK);before=snap(task);a.output.mkdir()
    result=dict(task_id=TASK,source_task=SOURCE,started=datetime.datetime.now().astimezone().isoformat(),passed=False,
                source_Task_modified=False,model_or_numeric_execution=False,automatic_retry=False)
    try:
        (a.output/'registration-before.json').write_text(json.dumps(before,indent=2)+'\n')
        for name,spec in sorted(before['artifacts'].items()):
            target=a.output/safe_name(name);target.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();n=0
            with requests.get(spec['url'],headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as response:
                response.raise_for_status();need(response.status_code==200,'HTTP200 required');response.raw.decode_content=False
                with target.open('xb') as f:
                    for b in iter(lambda:response.raw.read(1024**2),b''):
                        n+=len(b);need(n<=spec['bytes'],'oversize');h.update(b);f.write(b)
            need(n==spec['bytes'] and h.hexdigest()==spec['sha256'],'full registered saved SHA')
        after=snap(task);need(before==after,'stable registration across full readback')
        (a.output/'registration-after.json').write_text(json.dumps(after,indent=2)+'\n')
        receipt=json.loads((a.output/'preserved-source-binding.json').read_bytes())
        need(receipt['task_id']==TASK and receipt['source_task']==SOURCE and receipt['source_task_status']=='failed','actual source identity')
        need(receipt['software_matrix_reexecuted'] is False and receipt['source_modified'] is False and receipt['scientific_acceptance'] is False,'preservation-only boundary')
        need(set(before['artifacts'])=={'preserved-source-binding.json'}|{'preserved/'+n for n in receipt['preserved_files']},'all declared and only declared outputs')
        for n,s in receipt['preserved_files'].items():
            need({k:before['artifacts']['preserved/'+n][k] for k in ('bytes','sha256')}==s,'source declared SHA equals saved registered SHA')
        original=json.loads((a.output/'source/software-runtime-result.json').read_bytes());need(original['task_id']==SOURCE,'original report Task')
        result.update(passed=True,registered_outputs=len(before['artifacts']),saved_bytes=sum(v['bytes'] for v in before['artifacts'].values()),original_report_passed=original['passed'],original_error_type=original.get('error_type'),original_error=original.get('error'),scientific_acceptance=False)
    finally:
        result['finished']=datetime.datetime.now().astimezone().isoformat()
        with (a.output/'collection-receipt.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
