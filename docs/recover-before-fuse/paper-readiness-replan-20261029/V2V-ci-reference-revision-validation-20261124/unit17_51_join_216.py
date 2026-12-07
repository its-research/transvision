"""Reuse unit-success artifacts from the stopped quartet in the frozen 216 strict join."""
import ast
import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from collect_revised_coverage import CoverageReader, FLAGS, document, validate_join
from historical_worker_placement import verify_worker
from join_216_collect import HOST, RESULTS, names, publish
from join_216_stage import SSH, put
from join_direct_historical_receipts import historical_source
from prepare_control_census import ROOT, digest, encoded, metadata_for, save_once
from prepare_revised_join import PARENT, build

UNITS = (17, 51)
BASE = '/run/media/lbin/data/recover-before-fuse/V2V-units17-51-receipt-join-20261127'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
FRESH = '703545f3dd8a4d538d26b0d215c1e04c'
FRESH_SHA = 'fb415612ca7671e5489346115cf1a4472605ff49a52d91cc8cf1b1b4383429f9'
SEM = '44dffc704c69450282e73cb60b63334b'
SEM_SHA = 'c5d438496c4ce949ced2623df958922c033fe11c28e63199abe713c873d3d315'
RAW = '64e68ffb60704345af095d2f60b264fd'


def adapter(name):
    # Preserve the previously sealed 24/33 runner and its digest.
    src = (ROOT/name).read_text()
    assert src.count('(24, 33)') == 1
    return src.replace('(24, 33)', repr(UNITS)).encode()


def external(command, **kwargs):
    return subprocess.run([*SSH,command], check=True, **kwargs)


def prepare(n):
    assert n in UNITS and digest((ROOT/'project-acceptance-reference.json').read_bytes()) == REV
    c = CoverageReader()
    row, (_, review, review_sha) = historical_source(c,n)
    prior = json.loads((ROOT/f'historical-unit{n}-fresh-state-task.json').read_bytes())
    assert (prior['task'],prior['source_sha256'],prior['review_sha256'],prior['raw_task']) == (FRESH,FRESH_SHA,review_sha,RAW)
    raw, sem, fresh = (c.get_task(t) for t in (RAW,SEM,FRESH))
    assert raw['status'] == sem['status'] == 'completed' and fresh['status'] == 'stopped'
    assert sem['parent'] == json.loads((ROOT/f'historical-unit{n}-semantic-task.json').read_bytes())['task']
    assert digest(sem['script']['diff'].encode()) == SEM_SHA == digest((ROOT/'unit17-51-semantic-followup/historical_semantics.py').read_bytes())
    assert digest(fresh['script']['diff'].encode()) == FRESH_SHA
    verify_worker(c,fresh,prior)
    assert sem['last_worker'] == '10.100.34.18-A100:gpu0,1,2,3'
    routes = {k: RAW if k in ('raw','factors') else FRESH if k=='fresh_state' else SEM for k in FLAGS}
    pins = {k:digest(c.get_task(t)['script']['diff'].encode()) for k,t in routes.items()}
    def reference(task, key):
        a = metadata_for(task,key)
        return dict(task=task['id'],key=key,bytes=a['content_size'],sha256=a['hash'])
    refs = {k:reference(c.get_task(t),f'unit{n}-independent-{k}') for k,t in routes.items()}
    readback = prior['readback']
    assert readback == reference(raw,readback['key'])
    result,_ = document(c,fresh,refs['fresh_state']['key'])
    art = metadata_for(fresh,f'unit{n}-fresh_state-log')
    body = c.read_artifact(art)
    assert len(body)==art['content_size'] and digest(body)==art['hash']
    steps = [json.loads(line) for line in body.splitlines() if line.startswith(b'{')]
    shards = result['parallel_execution']['shards']
    assert {x['rank'] for x in shards}==set(range(4)) and steps[-1]['aggregate_states_observed']==result['result']['states']
    for shard in shards:
        rows = [x for x in steps if x['rank']==shard['rank']]
        assert rows[0]['kind']=='fresh_state_shard_started' and all(x['pid']==shard['pid'] for x in rows)
        assert rows[-1]['progress']['states']==shard['result']['states']
    hist = dict(review_task=review['id'],review_sha256=review_sha,readback=readback)
    spec = dict(row['case'],unit=n,producer=row['producer'],archive=row['archive'],factor_rows=row['case']['expected_original_factor_rows'])
    src = build(c.get_task(PARENT)['script']['diff'],spec,routes,pins,REV,historical=hist)
    source_sha = digest(src.encode())
    reg = dict(unit=n,task='ssh216:unit%d:%s'%(n,source_sha),parent=PARENT,source_sha256=source_sha,reference_sha256=REV,**hist)
    asset, = [ast.literal_eval(node.value) for node in ast.parse(src).body if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='ASSET']
    inputs = [readback,asset,*refs.values(),dict(task=row['producer'],**row['archive'])]
    manifest = dict(registration=reg,refs=inputs,source_tasks=sorted(set(routes.values())),
                    fresh_log=reference(fresh,art['key']),fresh_source_sha256=FRESH_SHA,
                    fresh_batch_status=fresh['status'],fresh_publication_requires_success=True)
    return c,src,manifest


FETCH = """import hashlib,json,os,sys,urllib.request
from pathlib import Path
url,token,name,size,pin=json.load(sys.stdin)
path=Path(name)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
if not path.exists():
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*args):return None
 tmp=path.with_suffix('.partial.'+str(os.getpid()))
 try:
  client=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
  with client.open(urllib.request.Request(url,headers={'Authorization':token,'Accept-Encoding':'identity'}),timeout=120) as response,tmp.open('xb') as out:
   for b in iter(lambda:response.read(1048576),b''):
    assert out.tell()+len(b)<=size
    out.write(b)
  assert tmp.stat().st_size==size and sha(tmp)==pin
  os.link(tmp,path)
 finally:
  if tmp.exists():tmp.unlink()
assert path.stat().st_size==size and sha(path)==pin
"""


def stage(n):
    c,src,m = prepare(n)
    def store(name,body):
        put(name,body,remote_root=BASE)
    store(f'unit{n}-source.py',src.encode())
    for t in m['source_tasks']:
        store(f'unit{n}-{t}-source.py',c.get_task(t)['script']['diff'].encode())
    for ref in m['refs']:
        a=metadata_for(c.get_task(ref['task']),ref['key'])
        assert (a['hash'],a['content_size'])==(ref['sha256'],ref['bytes'])
        name=f'unit{n}-{ref["key"]}.artifact'
        if ref['bytes']<=2500000:
            body=c.read_artifact(a)
            assert digest(body)==ref['sha256'] and len(body)==ref['bytes']
            store(name,body)
        else:
            u=urlsplit(a['uri'])
            assert u.scheme=='http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081') and not (u.query or u.fragment)
            external('python3 -c '+shlex.quote(FETCH),input=encoded([a['uri'],c.authorization,BASE+'/inputs/'+name,ref['bytes'],ref['sha256']]))
    store(f'unit{n}-inputs.json',encoded(m))
    print('staged',n,flush=True)


def make_entry(folder, revision):
    n=int(folder.name.removeprefix('unit'))
    assert n in UNITS and revision==REV
    m=json.loads((folder/'inputs.json').read_bytes())
    ex=json.loads((folder/'execution.json').read_bytes())
    reg=m['registration']
    assert reg['unit']==ex['unit']==n and ex['host']==HOST and reg['parent']==PARENT
    assert ex['registered_join_task']==reg['task'] and ex['registered_source_sha256']==reg['source_sha256']
    assert ex['input_manifest_sha256']==digest((folder/'inputs.json').read_bytes())
    assert ex['runner_sha256']==digest(adapter('join_216_run.py'))
    assert ex['python'].startswith('3.12.') and (ex['numpy'], ex['scipy'])==('1.26.4','1.14.1')
    assert ex['mount'][1] in {'ext4','xfs','btrfs','zfs'} and set(ex['files'])==set(names(n))
    assert all(digest((folder/k).read_bytes())==v for k,v in ex['files'].items())
    terminals=json.loads((folder/'unit-success-events.json').read_bytes())
    assert set(terminals)=={'fresh_state','structure','causal','conditional_action_search'}
    for kind, evidence in terminals.items():
        assert evidence['task']==(FRESH if kind=='fresh_state' else SEM)
        assert evidence['line']==f'{n} {kind} verified' and evidence['timestamp']>0
    p=folder/names(n)[1]
    proof=json.loads(p.read_bytes())
    assert proof['reference_sha256']==REV and proof['unit']==n and proof['case_acceptance_verified'] is True
    return dict(unit=n,mode='ssh216_archive_six_check_join',host=HOST,database_sha256=proof['database_sha256'],
                events=proof['events'],factor_rows=proof['rows'],proof=str(p.relative_to(ROOT)),sha256=digest(p.read_bytes()),
                execution_sha256=digest((folder/'execution.json').read_bytes()),
                success_events_sha256=digest((folder/'unit-success-events.json').read_bytes()))


def collect(n):
    c,_,m=prepare(n)
    folder=RESULTS/f'unit{n}'
    folder.mkdir(parents=True,exist_ok=True)
    terminals={}
    for tid,kinds in ((FRESH,('fresh_state',)),(SEM,('structure','causal','conditional_action_search'))):
        events=c._api('events.get_task_log',dict(task=tid,batch_size=10000,navigate_earlier=True,order='asc'))['events']
        for kind in kinds:
            line=f'{n} {kind} verified'
            match,=[e for e in events if line in e['msg'].splitlines()]
            terminals[kind]=dict(task=tid,line=line,timestamp=match['timestamp'])
    save_once(folder/'unit-success-events.json',encoded(terminals))
    def pull(key,path):
        body=external('cat '+shlex.quote(BASE+'/'+path),stdout=subprocess.PIPE).stdout
        save_once(folder/key,body)
    for k in (*names(n),'execution.json'):
        pull(k,f'unit{n}/result/{k}')
    pull('inputs.json',f'inputs/unit{n}-inputs.json')
    assert (folder/'inputs.json').read_bytes()==encoded(m)
    def read(k):
        b=(folder/(k+'.json')).read_bytes()
        return json.loads(b),b
    proof,_=validate_join(c,n,m['registration'],REV,True,read)
    assert all(ref in m['refs'] for ref in proof['sources'].values())
    return make_entry(folder,REV)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['stage','run','collect'])
    action=p.parse_args().action
    if action=='stage':
        external('mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p '+BASE+'/inputs')
        for filename in ('join_216_run.py','join_216_launch.py'):
            put(filename,adapter(filename),remote_root=BASE)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(stage,UNITS))
    elif action=='run':
        def launch(n):
            # The launcher's exclusive directory creation prevents repeating an attempt.
            external(f'cd {BASE} && test -f join_216_launch.py && python3 -Bu join_216_launch.py {n}')
        external(f'cd {BASE} && (test -e join_216_launch.py || ln inputs/join_216_launch.py .) && cmp inputs/join_216_launch.py join_216_launch.py')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(launch,UNITS))
    else:
        publish([collect(n) for n in UNITS], REV)
