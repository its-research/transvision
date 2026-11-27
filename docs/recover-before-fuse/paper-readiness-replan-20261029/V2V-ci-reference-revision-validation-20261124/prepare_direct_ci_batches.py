"""Register, release and collect bounded four-case batches for all remaining direct historical productions."""
import argparse
import ast
import base64
from collections import Counter
import fcntl
import gzip
import io
import json
from pathlib import Path
import zipfile

from direct_ci_case import ORIGINAL, PREFILTER, verify_result
from direct_ci_catalog import CATALOG, build as build_catalog, check_live
from prepare_control_census import (
    ClearML, ELIGIBLE_POOLS, ROOT, SAMPLE, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once,
)
from prepare_historical_ci_followup import CENSUS, FROZEN, json_receipt
from prepare_same_sequence_ci_controls import RECURSIVE, assignments, sample_receipt, source as six_source
from verify_late_ci_histories import MODULES, RUNTIME_FILES

PARENT = '940e09fd482a4a4989063357f2ce06d4'
PARENT_SHA = '3cc302ec8a866ae247ba0a90174c9fe3681a72eab3aa7825703af929c2ee9612'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
CATALOG_SHA = '6a42b4569dfb42d9d7edefc6fe3f9613d9af45743d0183df678b5382851f5e76'
POOLS = {'GPU4-A100': '10.100.34.18-A100', **ELIGIBLE_POOLS}
WORKERS = tuple(host+':'+slot for host in POOLS.values() for slot in ('gpu0,1,2,3','gpu4,5,6,7'))
RECORD = ROOT/'direct-ci-batch-tasks.json'
REMOTE_ENTRY = 'review-direct-ci-batch.py'


def build_programs(catalog):
    trace = encoded(catalog)
    assert CATALOG.read_bytes() == trace and digest(trace) == CATALOG_SHA
    parent, previous_package = six_source()
    assert digest(parent.encode())==PARENT_SHA
    prev = assignments(parent,{'PACKAGE','PACKAGE_SHA','FILES','PLAN_SHA','WITNESS_SHA','CENSUS_CODE','CENSUS_CODE_SHA'})
    old = base64.b64decode(prev['PACKAGE'],validate=True)
    assert digest(old)==prev['PACKAGE_SHA']==previous_package
    with zipfile.ZipFile(io.BytesIO(old)) as archive:
        assert len(archive.namelist())==len(prev['FILES']) and set(archive.namelist())==set(prev['FILES'])
        files = {k:archive.read(k) for k in archive.namelist()}
    for k,raw in files.items():
        assert dict(bytes=len(raw),sha256=digest(raw))==prev['FILES'][k]
    census = gzip.decompress(base64.b64decode(prev['CENSUS_CODE'],validate=True))
    assert digest(census)==prev['CENSUS_CODE_SHA']
    files.update({'direct-ci-catalog.json':trace,'scan_ci_state_charges.py':census,
                  'direct_ci_case.py':(ROOT/'direct_ci_case.py').read_bytes()})
    for name,pin in [('original-runtime-manifest.json',ORIGINAL),('actual-runtime-manifest.json',PREFILTER)]:
        files[name]=(FROZEN/name).read_bytes()
        assert digest(files[name])==pin
    original_forest = (FROZEN/'original-persistent_forest-source-preserved.py').read_bytes()
    src = json.loads(files['original-runtime-manifest.json'])['sources']
    assert src[str(MODULES/'persistent_forest.py')] == dict(bytes=len(original_forest),sha256=digest(original_forest))
    files['original-persistent-forest.py']=original_forest
    output = io.BytesIO()
    with zipfile.ZipFile(output,'w') as archive:
        for name,raw in sorted(files.items()):
            info=zipfile.ZipInfo(name,(2026,11,24,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.create_system=3
            info.external_attr=0o600<<16
            archive.writestr(info,raw)
    payload=output.getvalue()
    members={n:dict(bytes=len(v),sha256=digest(v)) for n,v in sorted(files.items())}
    constants=dict(PACKAGE=base64.b64encode(payload).decode(),PACKAGE_SHA=digest(payload),FILES=members,POOLS=WORKERS,
                   SAMPLE_TASK=SAMPLE,PLAN_SHA=prev['PLAN_SHA'],WITNESS_SHA=prev['WITNESS_SHA'],CATALOG_SHA=CATALOG_SHA,
                   RUNTIME_NAMES=tuple(str(MODULES/(n+'.py')) for n in RUNTIME_FILES))
    names={'extract_package','sqlite_member','checked_download','verify_predecessor'}
    helpers={n.name:ast.get_source_segment(parent,n) for n in ast.parse(parent).body if isinstance(n,ast.FunctionDef) and n.name in names}
    assert set(helpers)==names
    header='from clearml import Task\nfrom clearml.backend_api.session import Session\nimport requests\n'
    header+=''.join(f'{k} = {v!r}\n' for k,v in constants.items())
    implementation='\n\n'.join(helpers.values())+'\n\n'+(ROOT/'direct_ci_batch_worker.py').read_text()
    scripts=[]
    for units in catalog['batches']:
        program=f'UNITS = {tuple(units)!r}\n'+header+implementation
        compile(program,REMOTE_ENTRY,'exec')
        scripts.append(program)
    return scripts,constants['PACKAGE_SHA']


def name_for(units,sha):
    return 'V2V direct CI controls units '+'-'.join(map(str,units))+' '+sha[:12]


def register(client, catalog, programs, package_sha):
    project = check_live(client,catalog)
    parent = client.get_task(PARENT)
    assert parent['project']==project and digest(parent['script']['diff'].encode())==PARENT_SHA and parent['container']['image']==IMAGE
    req=parent['script']['requirements']
    assert {'clearml==2.1.2','numpy==1.26.4','scipy==1.14.1'} <= set(req['pip'].splitlines())
    jobs=[]
    for units,program in zip(catalog['batches'],programs,strict=True):
        sha=digest(program.encode())
        name=name_for(units,sha)
        task=register_derived_task(client,parent,name,REMOTE_ENTRY,program)
        assert task['container']['image']==IMAGE and task['script']['requirements']==req
        jobs.append(dict(task=task['id'],units=units,source_sha256=sha))
        print('registered',units,task['id'],task['status'],flush=True)
    assert len({j['task'] for j in jobs})==len(jobs)==15
    save_once(RECORD,encoded(dict(parent=PARENT,project=project,image=IMAGE,requirements_sha256=digest(encoded(req)),
                                  prerequisite_sample=SAMPLE,catalog_sha256=CATALOG_SHA,package_sha256=package_sha,
                                  pools=POOLS,jobs=jobs,formal_acceptance=False)))


def validate_admission(a, task, job, rows, package_sha, sample_sha):
    assert a['task']==task['id'] and a['worker']==task['last_worker'] and a['worker'] in job.get('placement_workers',WORKERS)
    assert a['catalog_sha256']==CATALOG_SHA and a['package_sha256']==package_sha
    assert a['sample_task']==SAMPLE and a['sample_sha256']==sample_sha and a['units']==job['units']
    variants={rows[u]['production_manifest_sha256'] for u in job['units']}
    assert set(a['variants'])==variants
    plan=json.loads((ROOT/'package-manifest.json').read_bytes())['files']
    for pin,result in a['variants'].items():
        full=result['full_witnesses']
        assert result['manifest']==pin and full['scope']=='isolated event 000047 witnesses'
        assert full['plan_sha256']==plan['validation-plan.json']['sha256'] and full['witness_sha256']==plan['witness.tar.gz']['sha256']
        assert full['numpy']=='1.26.4' and full['scipy']=='1.14.1' and full['blas']==result['blas']
        assert set(full['reports'])==set(result['witnesses'])=={'34','43'}
        assert all(v['all_nine_means_and_full_covariance_match_QR'] is True for v in full['reports'].values())
        assert full['full_unit_acceptance'] is full['all81_consistency_proven'] is False
        lib,=full['blas']
        assert lib['sha256']=='9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5' and lib['RTLD_NOLOAD']
        assert lib['interfaces'] and all(x['threads']==1 for x in lib['interfaces'])


def collect(client, task, job, rows, package_sha, sample_sha, *, admission_key='direct-ci-worker-admission'):
    arts={a['key'] for a in task['execution'].get('artifacts',[])}
    key=admission_key
    if key not in arts:
        assert task['status']!='completed'
        if admission_key == 'direct-ci-worker-admission':
            assert not any(k.endswith('-direct-ci-review') for k in arts)
        else:
            assert not any(f'unit{n}-direct-ci-review' in arts for n in job['units'])
        return []
    admission,meta=json_receipt(client,task,key)
    validate_admission(json.loads(admission),task,job,rows,package_sha,sample_sha)
    output=ROOT/'direct-ci-registered-readbacks'/task['id']
    output.mkdir(parents=True,exist_ok=True)
    save_once(output/(key+'.json'),admission)
    accepted=[]
    for unit in job['units']:
        key=f'unit{unit}-direct-ci-review'
        if key not in arts:
            continue
        blob,_=json_receipt(client,task,key)
        with gzip.open(io.BytesIO(blob),'rb') as zipped:
            raw=zipped.read(8*1024**2+1)
        assert len(raw)<=8*1024**2
        wrapper=json.loads(raw)
        member=Path(wrapper['member'])
        assert member.name=='sequence-0.sqlite' and not member.is_absolute() and '..' not in member.parts
        assert wrapper['task']==task['id'] and wrapper['worker']==task['last_worker'] and wrapper['unit']==unit
        assert wrapper['admission_sha256']==meta['hash'] and wrapper['sample_task']==SAMPLE and wrapper['sample_sha256']==sample_sha
        assert wrapper['package_sha256']==package_sha and wrapper['catalog_sha256']==wrapper['review']['catalog_sha256']==CATALOG_SHA
        verify_result(rows[unit],wrapper['review'])
        save_once(output/(key+'.json.gz'),blob)
        accepted.append(unit)
    if task['status']=='completed':
        assert set(accepted)==set(job['units'])
    return accepted


def assert_program(client, batch, code, record):
    fields=['id','parent','project','name','status','container.image','script.entry_point','script.requirements','script.diff','execution.artifacts','last_worker']
    task,=client._api('tasks.get_all',{'id':[batch['task']],'only_fields':fields})['tasks']
    assert task['project']==record['project'] and task['parent']==PARENT and task['id']==batch['task']
    assert task['container']['image']==IMAGE and task['script']['requirements'] and digest(encoded(task['script']['requirements']))==record['requirements_sha256']
    assert task['script']['entry_point']==REMOTE_ENTRY and task['script']['diff']==code
    assert task['name']==name_for(batch['units'],batch['source_sha256'])
    return task


def advance(client, catalog, programs, package_sha):
    record=json.loads(RECORD.read_bytes())
    assert record['parent']==PARENT and record['catalog_sha256']==CATALOG_SHA and record['package_sha256']==package_sha
    assert record['pools']==POOLS and record['image']==IMAGE and record['prerequisite_sample']==SAMPLE
    jobs=record['jobs']
    assert [b['units'] for b in jobs]==catalog['batches'] and [b['source_sha256'] for b in jobs]==[digest(p.encode()) for p in programs]
    assert len({b['task'] for b in jobs})==len(jobs)
    controls_id = PARENT
    placement = ROOT/'same-sequence-3090-placement.json'
    if placement.exists():
        control = json.loads(placement.read_bytes())
        assert control['parent'] == PARENT
        controls_id = control['task']
    ids={j['task'] for j in jobs}|{SAMPLE,PARENT,controls_id,RECURSIVE,CENSUS}
    live={t['id']:t for t in client._api('tasks.get_all',{'id':sorted(ids),'page_size':100,
          'only_fields':['id','status','parent','project','execution.artifacts']})['tasks']}
    assert set(live)==ids and all(t['project']==record['project'] for t in live.values())
    assert all(live[j['task']]['parent']==PARENT for j in jobs)
    if live[SAMPLE]['status']!='completed':
        assert all(live[j['task']]['status']=='created' for j in jobs)
        print('awaiting both full numerical witnesses',live[SAMPLE]['status'],'prepared units',len(catalog['units']))
        return
    sample_sha=sample_receipt(client,client.get_task(SAMPLE))
    rows={r['unit']:r for r in catalog['units']}
    ready=[]
    checked=[]
    states=Counter()
    from rolling_direct_ci import placements, validate_group
    rolling = placements()
    for job,code in zip(jobs,programs,strict=True):
        task=live[job['task']]
        if job['task'] in rolling:
            group=rolling[job['task']]
            assert all(live[tid]['status']=='created' for tid in group['parents'])
            if job['task']==group['parents'][0]:
                actual=validate_group(client,group,jobs,programs)
                states[actual['status']]+=len(group['parents'])
                if actual.get('execution',{}).get('artifacts') or actual['status']=='completed':
                    checked.extend(collect(client,actual,dict(units=group['units'],placement_workers=[actual['last_worker']]),
                                           rows,package_sha,sample_sha))
            continue
        alternate_path = ROOT/f"direct-3090-{job['task']}.json"
        if alternate_path.exists():
            alt = json.loads(alternate_path.read_bytes())
            assert task['status']=='created' and alt['parent']==task['id'] and alt['units']==job['units']
            worker = '10.100.34.27-3090:gpu4,5,6,7'
            alternate = client.get_task(alt['task'])
            assert alternate['parent']==task['id'] and alternate['container']['image']==IMAGE
            base = f'POOLS = {WORKERS!r}'
            assert code.count(base)==1
            assert alternate['script']['diff']==code.replace(base,f'POOLS = {(worker,)!r}')
            assert digest(alternate['script']['diff'].encode())==alt['source_sha256']
            states[alternate['status']]+=1
            if alternate.get('execution',{}).get('artifacts'):
                checked.extend(collect(client,alternate,dict(job,placement_workers=[worker]),rows,package_sha,sample_sha))
            continue
        states[task['status']]+=1
        if task['status']=='created':
            ready.append((job,code))
        elif task['status']=='completed' or task.get('execution',{}).get('artifacts'):
            verified=assert_program(client,job,code,record)
            checked.extend(collect(client,verified,job,rows,package_sha,sample_sha))
    print('batch states',dict(sorted(states.items())),'units with registered reviews',sorted(checked),flush=True)
    if not ready:
        if states['in_progress']==states['queued']==0:
            print('all batch tasks terminal, reviewed',len(checked),'of',len(rows))
        return
    candidates=dict(POOLS)
    if live[RECURSIVE]['status']=='created':
        candidates.pop('GPU4-5090',None)
        if (ROOT/'recursive-ci-qualified-a100-placement.json').exists():
            candidates.pop('GPU4-A100',None)
    if controls_id != PARENT:
        assert live[controls_id]['parent'] == PARENT and live[PARENT]['status'] == 'created'
    if live[controls_id]['status']=='created' or live[CENSUS]['status']=='created':
        candidates.pop('GPU4-2080ti',None)
    job,code=ready[0]
    assert_program(client,job,code,record)
    queue=enqueue_on_idle_four(client,job['task'],pool_hosts=candidates)
    print('dispatched '+str(job['units'])+' to '+queue if queue else 'awaiting an eligible idle four-card worker')


def main():
    if not __debug__:
        raise RuntimeError('Registration and scientific receipt assertions must be enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    action=ap.add_mutually_exclusive_group()
    action.add_argument('--register',action='store_true')
    action.add_argument('--advance',action='store_true')
    args=ap.parse_args()
    catalog=build_catalog()
    programs,package_sha=build_programs(catalog)
    if args.register:
        register(ClearML(),catalog,programs,package_sha)
    elif args.advance:
        advance(ClearML(),catalog,programs,package_sha)
    else:
        print('direct historical units',len(catalog['units']),'batches',len(programs),'events',catalog['events'],
              'factor rows',catalog['factor_rows'],'package',package_sha,'script bytes',len(programs[0]))


if __name__=='__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

