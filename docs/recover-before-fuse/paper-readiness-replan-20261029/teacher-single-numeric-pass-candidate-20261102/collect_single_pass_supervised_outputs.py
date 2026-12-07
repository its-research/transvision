"""ClearML supervised-child downloader, explicitly distinct from Docker protocol.

Reads a trusted orchestration snapshot and independent terminal observation from
stdin. The caller must re-query ClearML registrations after this readback, then
verify any subsequently transported saved bytes. Does not grant acceptance.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import platform
import sys
import traceback
import urllib.parse
import urllib.request

TRANSPORT_SHA='86d5408ce28c5dae17dcf163b886b77d2fdc7263f615931618972e90bd2f241a'
MAX_FILE=32*1024**2
MAX_TOTAL=128*1024**2

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def load_transport():
    path=Path(__file__).resolve().parent/'single_pass_supervised_transport.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TRANSPORT_SHA
    spec=importlib.util.spec_from_file_location('_pinned_single_pass_supervised_transport',path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

def validate_plan(plan,transport):
    assert plan['kind']=='teacher_single_pass_supervised_outputs_readback_plan_v1'
    expected=plan['expected'];transport.terminal(plan['terminal_observation'],expected)
    inventory=plan['inventory']
    assert inventory['kind']=='teacher_single_pass_registered_small_outputs_v1'
    assert inventory['task_id']==expected['task_id'] and inventory['sequence_id']==expected['sequence_id']
    files=inventory['files'];names=[item['path'] for item in files]
    assert files and len(names)==len(set(names)) and transport.REQUIRED<=set(names)
    assert sum(item['bytes'] for item in files)<=MAX_TOTAL
    for item in files:
        relative=Path(item['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        assert type(item['bytes']) is int and 0<=item['bytes']<=MAX_FILE
        digest=item['sha256']
        assert type(digest) is str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
        registered=item['registered_artifact']
        assert registered['task_id']==expected['task_id']
        assert type(registered['key']) is str and registered['key']
        assert registered['sha256']==digest and registered['bytes']==item['bytes']
        url=urllib.parse.urlsplit(registered['url'])
        assert url.scheme=='http' and url.hostname=='10.100.34.118' and url.port==8081
        assert url.username is url.password is None and not url.fragment and not url.query
        assert url.path.startswith('/')
    assert plan['registration_snapshot_observed_at']
    assert plan['new_attempt_authorized'] is True
    return files

def collect(plan,output):
    assert platform.system()=='Linux' and not sys.flags.optimize
    transport=load_transport();files=validate_plan(plan,transport)
    output=Path(output).absolute()
    assert not output.exists() and output.parent.is_dir()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    output.mkdir()
    # Auth headers live only in memory; never put them in receipts or failures.
    headers=dict(plan['HTTP_headers']);headers['Accept-Encoding']='identity'
    opener=urllib.request.build_opener(NoRedirect())
    try:
        for item in files:
            target=output/item['path'];target.parent.mkdir(parents=True,exist_ok=True)
            request=urllib.request.Request(item['registered_artifact']['url'],headers=headers)
            h=hashlib.sha256();count=0
            with opener.open(request,timeout=90) as response, target.open('xb') as destination:
                assert response.status==200
                assert response.headers.get('Content-Encoding','identity').lower()=='identity'
                while True:
                    block=response.read(min(1024**2,item['bytes']-count+1))
                    if not block:break
                    count+=len(block);assert count<=item['bytes']
                    h.update(block);destination.write(block)
            assert count==item['bytes'] and h.hexdigest()==item['sha256']
        proof=transport.verify_saved(output,plan['inventory'],plan['terminal_observation'],plan['expected'])
        proof.update(registration_snapshot_observed_at=plan['registration_snapshot_observed_at'],
            live_registration_end_recheck_still_required=True,
            subsequent_saved_transport_SHA_still_required=True,
            full_teacher_scientific_acceptance=False)
        for name,value in [('registered-output-inventory.json',plan['inventory']),
                           ('independent-ClearML-Task-observation.json',plan['terminal_observation']),
                           ('Linux-registered-output-readback.json',proof)]:
            with (output/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
        return proof
    except BaseException as error:
        # Avoid urllib exception strings containing URLs or authentication data.
        with (output/'failure.json').open('x') as f:json.dump(dict(
            failure_type=type(error).__name__,partial_outputs_preserved=True,
            automatic_retry=False,scientific_acceptance=False),f)
        raise

def main():
    assert len(sys.argv)==2
    plan=json.load(sys.stdin)
    try:result=collect(plan,Path(sys.argv[1]))
    except BaseException as error:
        print(json.dumps(dict(failure_type=type(error).__name__,automatic_retry=False)),file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':main()
