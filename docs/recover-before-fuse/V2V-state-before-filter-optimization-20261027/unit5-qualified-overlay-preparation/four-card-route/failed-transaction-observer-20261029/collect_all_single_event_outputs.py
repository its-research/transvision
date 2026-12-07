"""Full registered-artifact collection, including admission or loader failures."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from urllib.parse import urlsplit
from collect_single_event import inspect
from single_event_common import require, relative_file, sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('task-id','contract','contract-sha256','original-database','output'):
        p.add_argument('--'+name,required=True)
    args=p.parse_args()
    require(sha(args.contract)==args.contract_sha256,'contract identity differs')
    contract=json.loads(Path(args.contract).read_bytes());contract['_verified_contract_sha256']=args.contract_sha256
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task=Task.get_task(task_id=args.task_id);task.reload()
    require(str(task.status) in ('completed','failed','stopped'),'task is not terminal')
    artifacts=dict(task.artifacts)
    require(artifacts,'no registered output; retain status, do not infer absence of work')
    out=Path(args.output).absolute()
    require(str(out).startswith('/Volumes/Data/test/recover-before-fuse/') and not out.exists() and
            not any(x.is_symlink() for x in (out,*out.parents)), 'new external collection directory required')
    out.mkdir(parents=True);files=out/'registered';files.mkdir()
    downloaded={}
    for index,(name,a) in enumerate(sorted(artifacts.items())):
        u=urlsplit(a.url)
        require(u.scheme=='http' and u.hostname=='10.100.34.118' and u.port==8081,'registered artifact host differs')
        target=files/('%02d.bin'%index);h=hashlib.sha256();count=0
        with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          stream=True,allow_redirects=False,timeout=(15,120)) as response:
            response.raise_for_status();response.raw.decode_content=False
            with target.open('xb') as stream:
                for block in iter(lambda:response.raw.read(1048576),b''):
                    stream.write(block);count+=len(block);h.update(block)
        require(count==a.size and h.hexdigest()==a.hash,'registered artifact full SHA differs: '+name)
        downloaded[name]=dict(bytes=count,sha256=h.hexdigest(),path=str(target),url=a.url)
        (out/'partial-registered-readback.json').write_text(json.dumps(downloaded,indent=2)+'\n')
    task.reload()
    require({k:(a.size,a.hash,a.url) for k,a in task.artifacts.items()} ==
            {k:(a.size,a.hash,a.url) for k,a in artifacts.items()},'terminal artifact inventory changed during collection')
    if 'single-transaction-diagnostic' not in downloaded:
        result=dict(complete_diagnostic=False,diagnostic_outcome='diagnostic_archive_unavailable',
                    independent_numeric_accepted=False,full81_accepted=False)
    else:
        root=out/'unpacked';root.mkdir();seen=set()
        with tarfile.open(downloaded['single-transaction-diagnostic']['path'],'r:gz') as tar:
            for member in tar:
                require(member.isfile() and member.name not in seen,'unsafe or duplicate diagnostic member')
                seen.add(member.name);target=relative_file(root,member.name);target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as stream:shutil.copyfileobj(tar.extractfile(member),stream,1048576)
                require(target.stat().st_size==member.size,'incomplete diagnostic member')
        result=inspect(root,contract,args.original_database)
    result.update(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,platform_status=str(task.status),
        all_registered_artifact_count=len(downloaded),all_registered_artifacts_full_SHA_readback=True,
        registered_artifacts=downloaded,original_failed_task_modified=False,automatic_retry=False)
    with (out/'all-registered-and-single-transaction-readback.json').open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('registered_artifacts','terminal','measured_capacity')}))


if __name__=='__main__':main()
