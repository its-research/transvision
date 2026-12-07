"""HTTP parser to real bounded archive verifier controls over local socketpair."""
import hashlib,json,socket,shutil,tempfile
from http.client import HTTPResponse
from pathlib import Path
from check_bounded_rank_pipeline import fixture
from original_forest_rank_job_v3_candidate import consume_http_response,sha
HERE=Path(__file__).resolve().parent

def main():
    controls=[]
    with tempfile.TemporaryDirectory(prefix='rbf-http-control-') as tmp:
        root=Path(tmp).resolve();code=root/'code';code.mkdir()
        for src in (HERE/'verify_original_forest_rank_v2_candidate.py', HERE.parent/'teacher-storage-candidate-20261014/stream_archive.py'):
            shutil.copyfile(src,code/src.name)
        pins={p.name:sha(p) for p in code.iterdir()}
        for case in ('valid','truncated','corrupted','bad-length','duplicate-length','transfer-encoding','content-encoding','http-error'):
            raw,inputs=fixture(root/(case+'-source'),0.0)
            output=root/(case+'-output');output.mkdir()
            body=raw; length=len(raw);extra='';status='200 OK'
            if case=='truncated':body=raw[:len(raw)//2]
            if case=='corrupted':body=bytes([raw[0]^1])+raw[1:]
            if case=='bad-length':length+=1
            if case=='duplicate-length':extra=f'Content-Length: {length}\r\n'
            if case=='transfer-encoding':extra='Transfer-Encoding: chunked\r\n'
            if case=='content-encoding':extra='Content-Encoding: gzip\r\n'
            if case=='http-error':status='503 Unavailable'
            left,right=socket.socketpair();left.settimeout(5);right.settimeout(5)
            try:
                right.sendall((f'HTTP/1.1 {status}\r\nContent-Length: {length}\r\n'+extra+'\r\n').encode()+body)
                right.shutdown(socket.SHUT_WR)
                response=HTTPResponse(left);response.begin()
                spec={'artifact':{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},'max_unpacked_bytes':1024**2,'max_members':20}
                contract={'resources':{'free_reserve_bytes':0},'source_pins':pins}
                try:
                    receipt=consume_http_response(response,root=code,out=output,spec=spec,contract=contract,source_pins=pins,**inputs)
                except Exception as exc:
                    assert case!='valid',(case,type(exc).__name__)
                    assert not (output/'rank0-verification.json').exists()
                    assert not list(output.glob('*.released.json'))
                    if case in ('truncated','corrupted'):assert (output/'rank0-scratch').exists()
                    else:assert not (output/'rank0-scratch').exists()
                    controls.append({'case':case,'rejected':True,'error_type':type(exc).__name__})
                else:
                    assert case=='valid' and receipt.exists()
                    assert not (output/'rank0-scratch').exists()
                    controls.append({'case':case,'verified_and_released':True})
                finally:response.close()
            finally:left.close();right.close()
    print(json.dumps({'controls':controls,'scientific_acceptance':False,'real_archive_processed':False,'scope':'HTTPResponse socketpair and actual archive verifier; no opener/authentication or full main qualification'}))
if __name__=='__main__':main()
