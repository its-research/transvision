"""One read-only registered rank0 transport. Preserve partials; no retries or model execution."""
from pathlib import Path
import datetime,hashlib,json,os,shutil,time,urllib.parse
import requests
from clearml import Task
from clearml.backend_api.session import Session
BASE=Path('/Volumes/Data/test/recover-before-fuse')
ROOT=BASE/'teacher1337-original-rank-transport-20261027/rank0'
META=Path(__file__).resolve().parent/'rank0-registered-source-live-20261027T1905.json'
def save(path,value):
    with path.open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
def main():
    assert not __import__('sys').flags.optimize
    meta=json.loads(META.read_bytes());assert meta['task_id']=='da292c8e4a084b689f8b1daedbc42cbd'
    assert meta['bytes']==61393088813 and meta['sha256']=='7531c8bc3a560f6f7fecf4afeff514d9eec88ba42362a68b74b08cd671535233'
    assert urllib.parse.urlsplit(meta['url']).netloc=='10.100.34.118:8081'
    assert not any(p.is_symlink() for p in [ROOT,*ROOT.parents])
    assert shutil.disk_usage(BASE).free>meta['bytes']+5*1024**3
    task=Task.get_task(task_id=meta['task_id']);task.reload();artifact=task.artifacts['replay-rank0']
    assert str(task.status)=='completed' and artifact.size==meta['bytes'] and artifact.hash==meta['sha256'] and artifact.url==meta['url']
    ROOT.mkdir(parents=True,exist_ok=False)
    save(ROOT/'started.json',{'at':datetime.datetime.now().astimezone().isoformat(),'source':meta,
         'PID':os.getpid(),'entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'automatic_retry':False,'numeric_execution':False,'source_deleted':False})
    partial=ROOT/'replay-rank0.tar.gz.partial';final=ROOT/'replay-rank0.tar.gz'
    h=hashlib.sha256();count=0;started=time.monotonic();last=started
    try:
        session=Session()
        with requests.get(meta['url'],headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
            assert response.status_code==200 and response.headers.get('Content-Encoding','identity') in ('','identity')
            if 'Content-Length' in response.headers:assert int(response.headers['Content-Length'])==meta['bytes']
            response.raw.decode_content=False
            with partial.open('xb') as out:
                for block in iter(lambda:response.raw.read(1024**2),b''):
                    count+=len(block);assert count<=meta['bytes'];assert shutil.disk_usage(ROOT).free>5*1024**3+len(block)
                    h.update(block);out.write(block)
                    now=time.monotonic()
                    if now-last>=30:
                        print(json.dumps({'phase':'registered_archive_readback','bytes':count,'expected_bytes':meta['bytes'],'wall_seconds':now-started}),flush=True);last=now
                out.flush();os.fsync(out.fileno())
        assert count==meta['bytes'] and h.hexdigest()==meta['sha256']
        verify=hashlib.sha256()
        with partial.open('rb') as source:
            for block in iter(lambda:source.read(4*1024**2),b''):verify.update(block)
        assert verify.hexdigest()==meta['sha256'] and partial.stat().st_size==meta['bytes']
        assert not final.exists();partial.rename(final)
        save(ROOT/'complete-readback.json',{'at':datetime.datetime.now().astimezone().isoformat(),'task_id':meta['task_id'],
             'artifact':'replay-rank0','path':str(final),'bytes':count,'sha256':verify.hexdigest(),
             'download_stream_SHA_and_full_local_reread_SHA_passed':True,'wall_seconds':time.monotonic()-started,
             'archive_members_not_yet_staged_or_independently_verified':True,'numeric_execution':False,
             'teacher1337_full_numeric_accepted':False,'teacher3407_modified':False,'source_deleted':False})
        print(json.dumps({'phase':'full_archive_transport_and_local_SHA_passed','bytes':count,'sha256':verify.hexdigest()}),flush=True)
    except BaseException as error:
        save(ROOT/'failure.json',{'at':datetime.datetime.now().astimezone().isoformat(),'error':type(error).__name__,'message':str(error),
             'received_bytes':count,'wall_seconds':time.monotonic()-started,'partial_preserved':partial.exists(),'automatic_retry':False})
        raise
if __name__=='__main__':main()
