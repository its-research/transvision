"""Linux complete registered small-output reader; no task mutation or retry.

Requires separate explicit readback authorization and the exact dispatch receipt.
Never imports a model, downloads original runtime/data, or runs numerical tests.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import time
import traceback

API='http://10.100.35.118:8008'
FILES='http://10.100.34.118:8081'
ENTRY_SHA='1359d4586e454045f1ba74f7d6404941f2ad86eea95a6076db222bc6e3b5f525'
READER_SHA='22e6dd8e3c20dda70722200a2759f2330b26bb14f1dc09884cb3431f9267a43c'
PACKAGE_SHA='862f14c5dcb8e40de0bb63030c0d5e9dbb78e5bf3fdb798e976a2045f6a40c94'


def need(ok,message):
    if not ok:
        raise ValueError(message)


def fingerprint(path):
    digest=hashlib.sha256();count=0
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):
            count+=len(block);digest.update(block)
    return dict(bytes=count,sha256=digest.hexdigest())


def relative_name(name):
    need(type(name) is str and name.startswith('runtime/'),'registered software output prefix')
    relative=name[len('runtime/'):]
    path=PurePosixPath(relative)
    need(relative not in ('','.','..') and not path.is_absolute() and '..' not in path.parts
         and str(path)==relative and '\\' not in relative,'safe saved output path')
    return relative


def snapshot(task,submission):
    task.reload();data=task.data.to_dict();parameters=task.get_parameters()
    need(task.id==submission['task_id'],'exact dispatched task')
    need(str(task.status) in ('completed','failed','stopped','closed','published'),'terminal before collection')
    entry=hashlib.sha256(data['script']['diff'].encode()).hexdigest()
    need(entry==ENTRY_SHA==submission['bootstrap_sha256'],'actual registered entry SHA')
    worker=data['last_worker'];bindings=submission['candidate_bindings']
    need(worker in bindings,'actual last worker is in approved candidate map')
    need(data['container']==submission['original_container'],'original container retained')
    need(parameters['General/components_publication_task']==submission['publication_task'] and
         parameters['General/four_card_component_once_authorized']=='yes' and
         json.loads(parameters['General/candidate_bindings_json'])==bindings,'exact dispatched parameters')
    records={}
    for name,asset in task.artifacts.items():
        relative_name(name)
        need(type(asset.size) is int and 0<=asset.size<=64*1024**2,'bounded software report size')
        need(type(asset.hash) is str and len(asset.hash)==64 and
             all(char in '0123456789abcdef' for char in asset.hash),'registered complete SHA256')
        need(asset.url.startswith(FILES+'/'),'original registered file server')
        records[name]=dict(bytes=asset.size,sha256=asset.hash,url=asset.url)
    need(records and sum(row['bytes'] for row in records.values())<=256*1024**2,
         'bounded complete small-output set')
    return dict(task_id=task.id,status=str(task.status),entry_sha256=entry,last_worker=worker,
                container=data['container'],parameters=parameters,artifacts=records)


def download(url,path,spec,headers):
    import requests
    path.parent.mkdir(parents=True,exist_ok=True)
    with requests.get(url,headers=headers,stream=True,allow_redirects=False,timeout=(15,120)) as response:
        response.raise_for_status();need(response.status_code==200,'exact saved output HTTP status')
        response.raw.decode_content=False;count=0
        with path.open('xb') as target:
            for block in iter(lambda:response.raw.read(4*1024**2),b''):
                count+=len(block);need(count<=spec['bytes'],'registered output size exceeded');target.write(block)
            target.flush();os.fsync(target.fileno())
    need(fingerprint(path)=={key:spec[key] for key in ('bytes','sha256')},'complete saved registered SHA')


def main():
    need(platform.system()=='Linux','Linux only; no Mac SHA/download processing')
    parser=argparse.ArgumentParser()
    parser.add_argument('--authorization',type=Path,required=True)
    parser.add_argument('--submission',type=Path,required=True)
    parser.add_argument('--once-claim',type=Path,required=True)
    parser.add_argument('--reader',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    grant=json.loads(args.authorization.read_bytes());submission=json.loads(args.submission.read_bytes())
    claim=json.loads(args.once_claim.read_bytes())
    need(grant.get('approved') is True and grant.get('allow_registered_small_artifact_readback') is True,
         'specific actual publication/execution/readback grant required')
    need(grant.get('scope')=='four-card original-runtime software components once; no model or training'
         and type(grant.get('human_approval_text')) is str and bool(grant['human_approval_text'].strip()),
         'recorded actual scoped approval, not a goal continuation')
    need(grant.get('bootstrap_sha256')==ENTRY_SHA and grant.get('reader_sha256')==READER_SHA and
         grant.get('package_sha256')==PACKAGE_SHA and grant.get('API')==API and grant.get('FILES')==FILES,
         'original source and destination grant bindings')
    need(fingerprint(args.authorization)['sha256']==claim['authorization_sha256'],'same actual dispatch grant')
    need(submission['stage']=='submitted' and submission['reader_sha256']==READER_SHA and
         submission['package_sha256']==PACKAGE_SHA,'single real submitted attempt')
    need(grant.get('publication_task')==submission['publication_task'] and
         claim['bootstrap_sha256']==ENTRY_SHA,'same published and dispatched attempt')
    need(not args.reader.is_symlink() and fingerprint(args.reader)['sha256']==READER_SHA,'exact independent reader source')
    args.output.mkdir();started=time.monotonic()
    receipt=dict(started_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=submission['task_id'],
                 passed=False,model_or_oracles_executed=False,Task_modified=False,automatic_retry=False)
    try:
        os.environ['CLEARML_FILES_HOST']=FILES
        from clearml import Task
        from clearml.backend_api.session import Session
        need(Session.get_api_server_host()==API and Session.get_files_server_host()==FILES,'original API and FILES')
        task=Task.get_task(task_id=submission['task_id'])
        before=snapshot(task,submission)
        (args.output/'registration-before.json').write_text(json.dumps(before,indent=2)+'\n')
        total=sum(row['bytes'] for row in before['artifacts'].values())
        need(shutil.disk_usage(args.output).free>=total+512*1024**2,'complete small-report save capacity')
        saved_root=args.output/'registered';saved_root.mkdir()
        headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
        for name,spec in sorted(before['artifacts'].items()):
            download(spec['url'],saved_root/relative_name(name),spec,headers)
        after=snapshot(task,submission)
        (args.output/'registration-after.json').write_text(json.dumps(after,indent=2)+'\n')
        need(before==after,'registration changed across complete transport; preserve attempt')
        worker=before['last_worker']
        binding=dict(task_id=before['task_id'],status=before['status'],entry_sha256=before['entry_sha256'],
                     registration_stable_across_transport=True,component_package_sha256=PACKAGE_SHA,
                     expected_worker=worker,expected_gpu_uuids=submission['candidate_bindings'][worker]['GPU_UUIDs'],
                     artifacts={name:{key:row[key] for key in ('bytes','sha256')}
                                for name,row in before['artifacts'].items()})
        (args.output/'independent-binding.json').write_text(json.dumps(binding,indent=2)+'\n')
        spec=importlib.util.spec_from_file_location('independent_runtime_reader',args.reader)
        reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
        proof=reader.verify(saved_root,binding)
        (args.output/'independent-saved-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
        receipt.update(passed=True,registered_outputs=len(before['artifacts']),saved_bytes=total,
                       actual_four_card_model_step_qualified=False,full_training_admitted=False)
    except BaseException as exc:
        receipt.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
    finally:
        receipt.update(finished_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       wall_seconds=time.monotonic()-started)
        with (args.output/'collection-receipt.json').open('x') as stream:
            json.dump(receipt,stream,indent=2);stream.write('\n')
        print(json.dumps(receipt),flush=True)
    need(receipt['passed'],'collection failed; preserve same outputs without retry')


if __name__=='__main__':main()
