"""Transport-only bootstrap. Concrete package SHA pins are prepended by the builder."""
from pathlib import Path, PurePosixPath
import datetime,hashlib,json,os,subprocess,sys,tarfile,tempfile
from urllib.parse import urlsplit
import requests
from clearml import Task
from clearml.backend_api.session import Session


def require(value,message):
    if not value:raise ValueError(message)


def main():
    task=Task.init();params=task.get_parameters()
    publisher=Task.get_task(task_id=params['General/single_event_publication_task']);publisher.reload()
    require(str(publisher.status)=='completed','source publication not completed')
    a=publisher.artifacts['single-event-candidate']
    require(a.size==PACKAGE_BYTES and a.hash==PACKAGE_SHA,'package registration differs')
    url=urlsplit(a.url);require(url.scheme=='http' and url.hostname=='10.100.34.118' and url.port==8081,'package host differs')
    grant=json.loads(params['General/single_event_authorization'])
    require(grant.get('human_approved') is True and grant.get('contract_sha256')==CONTRACT_SHA and
            grant.get('package_sha256')==PACKAGE_SHA and grant.get('maximum_event_calls')==1,
            'specific single-event authority absent')
    root=Path(tempfile.mkdtemp(prefix='rbf-single-event-transport-'))
    status=dict(started_at=datetime.datetime.now().astimezone().isoformat(),source_package_sha256=PACKAGE_SHA,
                full81_accepted=False,automatic_retry=False)
    try:
        package=root/'source.tar.gz';h=hashlib.sha256();count=0
        with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          stream=True,allow_redirects=False,timeout=(15,120)) as response:
            response.raise_for_status();response.raw.decode_content=False
            with package.open('xb') as stream:
                for block in iter(lambda:response.raw.read(1048576),b''):
                    stream.write(block);h.update(block);count+=len(block)
        require(count==PACKAGE_BYTES and h.hexdigest()==PACKAGE_SHA,'package full readback differs')
        source=root/'source';source.mkdir();seen=set()
        with tarfile.open(package,'r:gz') as tar:
            for member in tar:
                p=PurePosixPath(member.name)
                require(member.isfile() and member.name not in seen and len(p.parts)==1 and not p.is_absolute(),'unsafe source member')
                require(member.name in MEMBERS,'unexpected source member');seen.add(member.name)
                target=source/member.name
                with target.open('xb') as stream:
                    __import__('shutil').copyfileobj(tar.extractfile(member),stream,1048576)
                raw=target.read_bytes();pin=MEMBERS[member.name]
                require(len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256'],'source member differs')
        require(seen==set(MEMBERS),'incomplete source package')
        authority=root/'specific-human-authorization.json'
        authority.write_text(json.dumps(grant,sort_keys=True)+'\n')
        subprocess.run([sys.executable,'-I',str(source/'diagnostic_clearml_entry.py'),
            '--contract-sha256',CONTRACT_SHA,'--authorization',str(authority)],check=True,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        status['status']='diagnostic_entry_returned'
    except BaseException as error:
        status.update(status='loader_or_entry_failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        status['finished_at']=datetime.datetime.now().astimezone().isoformat()
        path=root/'loader-terminal.json';path.write_text(json.dumps(status,indent=2)+'\n')
        task.upload_artifact('single-event-loader-terminal',artifact_object=str(path),wait_on_upload=True)


if __name__=='__main__':main()
