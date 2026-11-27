"""Read the original six-check receipts and their current ClearML registrations on 216."""
import hashlib
import json
from pathlib import Path
import socket
import sys
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

BASE=Path(__file__).resolve().parents[1]
OLD='5a7c9d868e54432785b4591dc56f6cf3'
JOIN_PIN='bdb8d4d3b57adc03815ce762a9522d3f2a083d914c417888f0aef6570ec40df5'
DB='9e717766071e947474a37c5eeb67c938959c4723f3b813ba4b88e43d80b8909e'
FOLDER=BASE/'history'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args):return None


def digest(b):return hashlib.sha256(b).hexdigest()


def save(p,raw):
    if p.exists():assert p.read_bytes()==raw
    else:
        with p.open('xb') as f:f.write(raw)


def main():
    assert socket.gethostname()=='lbin-LEGION-REN7000K-26IOB'
    FOLDER.mkdir(exist_ok=True)
    i=BASE/'inputs'
    registration=json.loads((i/'registered-join-readback.json').read_bytes())
    assert registration['join_task']==OLD and set(registration['units'])=={'68'}
    headers={'Authorization':sys.stdin.read(),'Content-Type':'application/json','Accept-Encoding':'identity'}
    opener=build_opener(ProxyHandler({}),NoRedirect())
    cache={}
    def task(tid):
        if tid not in cache:
            req=Request('http://10.100.35.118:8008/tasks.get_by_id',data=json.dumps(dict(task=tid)).encode(),headers=headers)
            with opener.open(req,timeout=40) as r:cache[tid]=json.load(r)['data']['task']
        assert cache[tid]['id']==tid
        return cache[tid]
    def meta(ref):
        t=task(ref['task'])
        a,=[a for a in t['execution']['artifacts'] if a['key']==ref['key']]
        assert a['hash']==ref['sha256'] and a['content_size']==ref['bytes']
        return a
    def fetch(ref):
        assert task(ref['task'])['status']=='completed'
        a=meta(ref)
        u=urlsplit(a['uri'])
        assert u.scheme=='http' and u.netloc in {'10.100.34.118:8081','10.100.35.118:8081'} and not(u.query or u.fragment or u.username)
        with opener.open(Request(a['uri'],headers=headers),timeout=40) as r:
            raw=r.read(ref['bytes']+1)
        assert len(raw)==ref['bytes'] and digest(raw)==ref['sha256']
        save(FOLDER/(ref['key']+'.json'),raw)
        return json.loads(raw)
    assert registration['join_source_sha256']==digest(task(OLD)['script']['diff'].encode())=='ec65925280c1ed9bdbc3bce600ec0e973891a4bc852b67ae7e17b5a4c84cef6b'
    ref=registration['units']['68']['proof']
    assert ref['sha256']==JOIN_PIN
    proof=fetch(ref)
    summary=fetch(registration['summary'])
    assert summary['verified_cases']==[proof] and summary['pending']==summary['failed']==[]
    ar=fetch(registration['units']['68']['archive_receipt'])
    spec=json.loads((BASE.parent/'V2V-unit68-charge-20261127/inputs/unit68.json').read_bytes())
    assert proof['case_acceptance_verified'] and ar['all_event_ids_and_serialized_outputs_verified'] and ar['sqlite_quick_check']=='ok'
    assert ar['database']==spec['database'] and ar['database']['sha256']==DB==proof['database_sha256']
    assert proof['archive_readback_sha256']==registration['units']['68']['archive_receipt']['sha256']
    assert proof['producer']==spec['archive']['task']==ar['producer'] and ar['archive']==proof['archive']
    assert proof['case']==[3407,spec['case']['sequence_id'],100000] and proof['unit']==ar['unit']==68
    assert spec['archive']==dict(task=proof['producer'],key='unit68-complete-resume',**proof['archive'])
    assert task(proof['producer'])['status']=='completed'
    meta(spec['archive'])
    for interval in spec['intervals']:meta(interval['source_receipt'])
    flags=json.loads((i/'six-check-flags.json').read_bytes())
    assert set(flags)==set(proof['sources']) and len(flags)==6
    for k,p in proof['sources'].items():
        j=fetch(p)
        r=j.get('result',j);b=j.get('binding',r)
        assert b['database_sha256']==DB and all(r[f] is True for f in flags[k])
        if 'events' in r:assert r['events']==proof['events']
        if 'rows' in r:assert r['rows']==proof['rows']
        if k=='factors':assert r['raw_report_sha256']==proof['sources']['raw']['sha256']
        if k=='fresh_state':assert r['states']==85913 and r['predictions']==170217
    verified=dict(unit=68,join=ref,registered_source_sha256=registration['join_source_sha256'],archive=spec['archive'],
                  database_sha256=DB,files={p.name:digest(p.read_bytes()) for p in sorted(FOLDER.glob('*.json')) if p.name!='source-readback.json'})
    save(FOLDER/'source-readback.json',(json.dumps(verified,sort_keys=True,allow_nan=False)+'\n').encode())
    print('registered six-way historical join and all six original artifacts match',flush=True)


if __name__=='__main__':main()
