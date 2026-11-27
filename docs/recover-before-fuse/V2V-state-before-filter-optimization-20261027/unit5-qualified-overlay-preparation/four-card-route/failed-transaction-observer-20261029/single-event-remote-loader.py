PACKAGE_BYTES=2500054
PACKAGE_SHA='95a725128d50adddfc5e3838ebdccc200b07d8fccca61c14f42b6df66a9d875a'
CONTRACT_SHA='6d291580a32f844e50ae7fc2afbb8ee3eb3f9d1bd320559c3cbce834bc847c90'
MEMBERS={'capacity_observer.py': {'bytes': 9191, 'sha256': '50e2cbc7b6b81f256fbe4041bd0e80137e076a77cae913159d7d8c1a776c512c'}, 'single_event_common.py': {'bytes': 5321, 'sha256': '9f30a1f8a19662bb4b6336587c366724bb6a2dcb597627f7b8363d763ef6e1ca'}, 'run_single_event.py': {'bytes': 13072, 'sha256': 'bb7c3f4bd00dc4599796b2b0a674bf8e24ee28763e051f294c5a7f517cd16121'}, 'diagnostic_clearml_entry.py': {'bytes': 15888, 'sha256': '3d7a303ce1876233c3c2286678728600b7ca2df27d09ae937461d6647d9a15ad'}, 'single-event-contract.json': {'bytes': 938907, 'sha256': '6d291580a32f844e50ae7fc2afbb8ee3eb3f9d1bd320559c3cbce834bc847c90'}, 'collect_single_event.py': {'bytes': 6724, 'sha256': '4a1f9e95be6f084f580a075b2b04d90c1604713feca4c80ad94b157a84388bd8'}, 'unit5-qualified-output-prefilter-bootstrap.py': {'bytes': 11297548, 'sha256': '2514a096a2a7f62f3e6f8d20be787fa72ce5ef60ffd029693cd0e24833a0d03e'}}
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
