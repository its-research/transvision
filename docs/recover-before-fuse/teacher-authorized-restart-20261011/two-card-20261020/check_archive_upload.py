import hashlib,json,tempfile
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parent
source=(ROOT/'verified_archive_upload.py').read_text()
rows=[]
for case in ('success','remote_corrupt','remote_short','upload_failed','receipt_failed','local_changed'):
    with tempfile.TemporaryDirectory() as temp:
        archive=Path(temp)/'replay-rank0.tar.gz';data=b'archive bytes'*100;archive.write_bytes(data)
        raw=Path(temp)/'rank-0';raw.mkdir();(raw/'evidence').write_bytes(b'preserved')
        checksum=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        class Response:
            status_code=200
            def __enter__(self):return self
            def __exit__(self,*_):pass
            def raise_for_status(self):pass
            def iter_content(self,_):
                if case=='local_changed':archive.write_bytes(b'changed')
                yield b'wrong' if case=='remote_corrupt' else data[:-1] if case=='remote_short' else data
        class Task:
            id='fixture'
            artifacts={'replay-rank0':SimpleNamespace(size=len(data),hash=checksum(archive),url='http://fixture')}
            def reload(self):pass
            def upload_artifact(self,key,**kwargs):
                if case=='upload_failed' or (case=='receipt_failed' and key.endswith('byte-readback')):raise RuntimeError('injected transport failure')
        def write(path,x):
            with path.open('x') as f:json.dump(x,f)
        env={'sha':checksum,'hashlib':hashlib,'requests':SimpleNamespace(get=lambda *a,**kw:Response()),'routed_url':lambda u:u,'Session':lambda:SimpleNamespace(token='fixture'),'write':write}
        exec(source,env)
        failed=False
        try:env['upload_verified_archive'](Task(),'replay-rank0',archive)
        except (AssertionError,RuntimeError):failed=True
        assert failed==(case!='success')
        assert archive.exists()==(case!='success')
        assert (raw/'evidence').read_bytes()==b'preserved'
        rows.append({'case':case,'expected_result_confirmed':True})
(ROOT/'archive-upload-checks.json').write_text(json.dumps({'checks':rows,'transport_mocked':True,'real_remote_readback':False},indent=2)+'\n')
print(json.dumps(rows))
