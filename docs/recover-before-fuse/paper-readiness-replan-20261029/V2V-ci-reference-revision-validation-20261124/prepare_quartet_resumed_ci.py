"""Bind the four-unit numerical successor to its verified charge receipts and A100 placement."""
import ast
import base64
import inspect
import json

from collect_revised_coverage import CoverageReader
from prepare_control_census import ROOT,digest,encoded,enqueue_on_idle_four,register_derived_task,save_once
from prepare_same_sequence_ci_controls import assignments
from start_revised_structure_causal import replace_once

UNITS=(14,41,50,59)
BASE='0adb9be371674fb08ad47598553f856e'
BASE_PIN='223f25d839bb12dc2151bc5e2a7b18598608f250259e8ac2c4cf0b1e5bbafe98'
CHARGE='5ae68bcd8b1b40ed8142d2b4a46244f0'
HOST='10.100.34.18-A100'
WORKERS=tuple(HOST+':'+cards for cards in ('gpu0,1,2,3','gpu4,5,6,7'))
RECORD=ROOT/'quartet-resumed-numerical-14-41-50-59-a100.json'
ENTRY='quartet_resumed_numerical.py'


def run_pool(task,args,work,key,publish):
    unit=int(key.split('-')[0][4:])
    assert unit in PARALLEL_UNITS
    env=dict(os.environ,QUARTET_CI_UNIT=str(unit),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MALLOC_ARENA_MAX='2',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    log=work/(key+'.log')
    with log.open('x') as out, subprocess.Popen([sys.executable,'-Bu',str(args[0].parent/'quartet_resumed_ci.py'),
            *map(str,args[1:])],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as child:
        for line in child.stdout:
            out.write(line)
            if line.startswith('QUARTET_CI_STEP '):print(line.rstrip(),flush=True)
        status=child.wait()
    if status:
        with publish:assert task.upload_artifact(key+'-log',log,wait_on_upload=True)
        raise RuntimeError(f'{key} exited {status}: '+log.read_text()[-1200:])
    ranks=work/'ci-ranks.json'
    with publish:assert task.upload_artifact(f'unit{unit}-ci-ranks',ranks,wait_on_upload=True)


def build(src):
    assert digest(src.encode())==BASE_PIN
    from prepare_a100_5_23_32_35 import assignment
    src=replace_once(src,assignment(src,'POOLS'),f'POOLS = {WORKERS!r}')
    src=replace_once(src,'    assert worker in POOLS\n    sample_sha=',"""    assert worker in POOLS
    group=set(worker.rsplit(':gpu',1)[1].split(','))
    response=Session().send_request('workers','get_all',json={})
    response.raise_for_status()
    for peer in response.json()['data']['workers']:
        if (peer.get('task') or {}).get('id') not in (None,task.id) and peer['id'].startswith(worker.split(':')[0]+':'):
            assert ':gpu' in peer['id'] and group.isdisjoint(peer['id'].rsplit(':gpu',1)[1].split(','))
    sample_sha=""")
    src=replace_once(src,'        specs=[json.loads',"""        assert tuple(units)==PARALLEL_UNITS and len(os.sched_getaffinity(0))>=64
        for name,(pin,body) in RANK_FILES.items():
            raw=base64.b64decode(body,validate=True)
            assert hashlib.sha256(raw).hexdigest()==pin
            (root/name).write_bytes(raw)
        specs=[json.loads""")
    src=replace_once(src,"sum(s['database']['bytes']+s['archive']['bytes'] for s in specs)","sum(3*s['database']['bytes']+s['archive']['bytes'] for s in specs)")
    src=replace_once(src,"        run_checker(task,[root/'resumed_ci_case.py'","        run_pool(task,[root/'resumed_ci_case.py'")
    src=replace_once(src,'        key = f\'unit{unit}-resumed-ci-review\'', "        archive.unlink()\n        key = f'unit{unit}-resumed-ci-review'")
    src=replace_once(src,'def run_review(task,',inspect.getsource(run_pool)+'\n\ndef run_review(task,')
    parent=(ROOT/'unit53_216_steps8.py').read_text()
    names={'check_blas','combine'}
    body='from collections import Counter\nimport math\nWORKERS=16\n'+'\n'.join(ast.get_source_segment(parent,n) for n in ast.parse(parent).body if getattr(n,'name',None) in names)
    files={'quartet_resumed_ci.py':(ROOT/'quartet_resumed_ci.py').read_text(),'pool_aggregation.py':body}
    packs={}
    for name,s in files.items():
        compile(s,name,'exec');raw=s.encode();packs[name]=(digest(raw),base64.b64encode(raw).decode())
    src='RANK_FILES='+repr(packs)+'\nPARALLEL_UNITS='+repr(UNITS)+'\n'+src
    compile(src,ENTRY,'exec')
    return src


def resolve(c,base,reg):
    assert base['id']==reg['task']==BASE and reg['charge_task']==CHARGE and tuple(reg['units'])==UNITS
    r=json.loads(RECORD.read_bytes())
    t=c.get_task(r['task'])
    assert t['parent']==r['parent']==BASE and r['processes_per_unit']==16
    assert t['script']['entry_point']==ENTRY and digest(t['script']['diff'].encode())==r['source_sha256']
    assert t['script']['diff']==build(base['script']['diff']) and t['container']==base['container']
    return t,dict(reg,**r)


def main():
    c=CoverageReader()
    base=c.get_task(BASE)
    reg,=[d for d in (json.loads(p.read_bytes()) for p in ROOT.glob('resumed-ci-successor-*.json')) if d['task']==BASE]
    assert base['status']=='created' and reg['source_sha256']==BASE_PIN and reg['charge_task']==CHARGE
    src=build(base['script']['diff'])
    pin=digest(src.encode())
    task=register_derived_task(c,base,'V2V numerical CI 14 41 50 59 sixteen processes '+pin[:12],ENTRY,src)
    save_once(RECORD,encoded(dict(task=task['id'],parent=BASE,source_sha256=pin,units=UNITS,charge_task=CHARGE,
                                  processes_per_unit=16,workers=WORKERS)))
    task,_=resolve(c,base,reg)
    print(task['id'],task['status'],flush=True)
    if task['status']=='created':
        print('assigned queue',enqueue_on_idle_four(c,task['id'],pool_hosts={'GPU4-A100':HOST}),flush=True)


if __name__=='__main__':main()
