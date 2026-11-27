"""Download a single registered artifact on 216. Credentials only enter on stdin."""
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):return None


def main():
    request=json.load(sys.stdin)
    url=urlsplit(request['url'])
    assert url.scheme=='http' and url.netloc in {'10.100.34.118:8081','10.100.35.118:8081'} and not (url.query or url.fragment or url.username)
    ref=request['archive']
    assert ref['sha256']=='4a7a5d12c9b5b3b653b2761f1eb2d11722d2e662a195a03899631e78807473f8'
    dest=Path(__file__).with_name('production.tar.gz')
    if not dest.exists():
        from tempfile import NamedTemporaryFile
        import os
        with NamedTemporaryFile(dir=dest.parent) as partial:
            op=build_opener(ProxyHandler({}),NoRedirect())
            req=Request(request['url'],headers={'Authorization':request['auth'],'Accept-Encoding':'identity'})
            with op.open(req,timeout=60) as stream:
                assert stream.status==200
                while block:=stream.read(1024**2):
                    assert partial.tell()+len(block)<=ref['bytes']
                    partial.write(block)
            partial.flush()
            assert partial.tell()==ref['bytes']
            partial.seek(0)
            assert hashlib.file_digest(partial,'sha256').hexdigest()==ref['sha256']
            os.link(partial.name,dest)
    with dest.open('rb') as f:assert dest.stat().st_size==ref['bytes'] and hashlib.file_digest(f,'sha256').hexdigest()==ref['sha256']
    print('archive verified',ref['bytes'],ref['sha256'],flush=True)


if __name__=='__main__':main()
