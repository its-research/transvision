"""Run a pair of registered historical quartet joins on 216."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import shlex
import subprocess
from urllib.parse import urlsplit

from collect_revised_coverage import CoverageReader
from join_216_collect import QUARTET_PAIRS, publish, verified_readback
from join_216_stage import SSH, put, stage
from prepare_control_census import ROOT, digest
from prepare_historical_join import prepare


UNITS = (75, 78)
BASE_PATTERN = '/run/media/lbin/data/recover-before-fuse/V2V-units{}-{}-strict-join-20261127'
BASE = BASE_PATTERN.format(*UNITS)


def adapter(name, units=UNITS):
    assert units in QUARTET_PAIRS
    body = (ROOT/name).read_bytes()
    assert body.count(b'(24, 33)') == 1
    return body.replace(b'(24, 33)',repr(units).encode())


def remote(cmd):
    subprocess.run([*SSH,cmd],check=True)


def fetch_on_host():
    import fcntl
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys
    import urllib.request

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args):
            return None

    url,token,target,expected,pin = json.load(sys.stdin)
    path = Path(target)
    os.umask(0o077)
    with path.open('a+b') as out:
        fcntl.flock(out,fcntl.LOCK_EX)
        length = out.seek(0,os.SEEK_END)
        assert length <= expected
        out.seek(0)
        if length < expected:
            req = urllib.request.Request(url,headers={'Authorization':token,'Accept-Encoding':'identity'})
            opener = urllib.request.build_opener(NoRedirect(),urllib.request.ProxyHandler({}))
            with opener.open(req,timeout=120) as src:
                assert src.status == 200
                left = length
                while left:
                    block = out.read(min(left,1024**2))
                    assert block and src.read(len(block)) == block
                    left -= len(block)
                for block in iter(lambda:src.read(1024**2),b''):
                    assert out.tell()+len(block) <= expected
                    out.write(block)
            out.flush()
            os.fsync(out.fileno())
        assert out.seek(0,os.SEEK_END) == expected
        out.seek(0)
        h = hashlib.sha256()
        for block in iter(lambda:out.read(1024**2),b''):
            h.update(block)
        assert h.hexdigest() == pin


def direct_transfer(client, artifact, name, ref, *, remote_root):
    address = urlsplit(artifact['uri'])
    assert address.scheme=='http' and address.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    assert not (address.query or address.fragment)
    args = [artifact['uri'],client.authorization,f'{remote_root}/inputs/{name}',ref['bytes'],ref['sha256']]
    program = inspect.getsource(fetch_on_host)+'\nfetch_on_host()'
    subprocess.run([*SSH,'python3 -c '+shlex.quote(program)],input=json.dumps(args).encode(),check=True)


def run_join(n, remote_root=BASE):
    registration = prepare(CoverageReader(),n)
    assert registration and registration['status'] == 'created'
    stage(n,remote_root=remote_root,transfer=direct_transfer)
    # A completed run can be collected after a controller interruption.
    remote(f'cd {shlex.quote(remote_root)} && if ! test -f unit{n}/result/execution.json; '
           f'then python3 -Bu join_216_launch.py {n}; fi')
    revision = digest((ROOT/'project-acceptance-reference.json').read_bytes())
    return verified_readback(n, revision, remote_root=remote_root)


if __name__=='__main__':
    pairs = {f'{a}-{b}': (a,b) for a,b in QUARTET_PAIRS}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=pairs, default='75-78')
    units = pairs[parser.parse_args().pair]
    root = BASE_PATTERN.format(*units)
    revision = digest((ROOT/'project-acceptance-reference.json').read_bytes())
    remote(f'mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p {root}/inputs')
    for name in ('join_216_run.py','join_216_launch.py'):
        put(name,adapter(name,units),remote_root=root)
    remote(f'cd {root} && (test -f join_216_launch.py || ln inputs/join_216_launch.py .) '
           '&& cmp inputs/join_216_launch.py join_216_launch.py')
    with ThreadPoolExecutor(max_workers=len(units)) as pool:
        jobs = [pool.submit(run_join,n,root) for n in units]
        entries = [job.result() for job in jobs]
    publish(entries,revision)
