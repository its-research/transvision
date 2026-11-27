"""Run two registered direct-CI batches on the same quartet using four shared slots."""
import json
from prepare_control_census import ROOT,digest
from start_revised_structure_causal import replace_once

WORKER = '10.100.34.27-3090:gpu4,5,6,7'


POOL_WORKERS = ('10.100.34.27-3090:gpu0,1,2,3', WORKER)


def eligible_workers(group):
    if 'workers' in group:
        assert tuple(group['workers']) == POOL_WORKERS
        return POOL_WORKERS
    assert group['worker'] == WORKER
    return (WORKER,)


def placements():
    placements = {}
    for path in ROOT.glob('rolling-direct-3090-*.json'):
        group = json.loads(path.read_bytes())
        assert len(group['parents'])==len(set(group['parents']))==2
        eligible_workers(group)
        for tid in group['parents']:
            assert tid not in placements and not (ROOT/f'direct-3090-{tid}.json').exists()
            placements[tid]=group
    return placements


def program(jobs, codes, workers=(WORKER,)):
    assert workers in ((WORKER,), POOL_WORKERS)
    from prepare_direct_ci_batches import WORKERS
    a,b = [job['units'] for job in jobs]
    units = tuple(a+b)
    assert len(a)==4 and 1<=len(b)<=4 and len(set(units))==len(units)
    templates = [replace_once(src,f"UNITS = {tuple(job['units'])!r}",f'UNITS = {units!r}')
                 for job,src in zip(jobs,codes,strict=True)]
    assert templates[0]==templates[1]
    src=templates[0]
    for old,new in [
        (f'POOLS = {WORKERS!r}',f'POOLS = {workers!r}'),
        ('1 <= len(UNITS) <= 4 and len(os.sched_getaffinity(0)) >= len(UNITS)',
         '4 < len(UNITS) <= 8 and len(os.sched_getaffinity(0)) >= 4'),
        ("assert list(UNITS) in catalog['batches']",
         f"assert UNITS == tuple({a!r}+{b!r}) and {a!r} in catalog['batches'] and {b!r} in catalog['batches']"),
        ("sum(r['archive']['bytes']+r['database']['bytes'] for r in rows)",
         "sum(sorted((r['archive']['bytes']+r['database']['bytes'] for r in rows),reverse=True)[:4])"),
        ('ThreadPoolExecutor(max_workers=len(rows))','ThreadPoolExecutor(max_workers=4)')]:
        src=replace_once(src,old,new)
    if workers == POOL_WORKERS:
        # ClearML can allocate either quartet from the shared GPU4 queue.
        start = "    worker = Task.get_task(task_id=task.id).data.last_worker"
        src = replace_once(src, start, start + """
    import torch
    assert worker in POOLS and worker == os.environ['CLEARML_WORKER_ID']
    assert torch.cuda.device_count() == 4
    names = [torch.cuda.get_device_name(i) for i in range(4)]
    assert all('3090' in name for name in names)
    assert all(torch.ones(1, device=f'cuda:{i}').item() == 1 for i in range(4))
    assert task.upload_artifact('four-device-container-check', dict(worker=worker, devices=names, cuda_checks=4), wait_on_upload=True)""")
    compile(src,'rolling_direct_ci.py','exec')
    return src


def validate_group(c, group, jobs, programs):
    from prepare_direct_ci_batches import IMAGE
    by_id={j['task']:(j,code) for j,code in zip(jobs,programs,strict=True)}
    members,codes=zip(*(by_id[tid] for tid in group['parents']),strict=True)
    assert group['units']==[n for j in members for n in j['units']]
    workers=eligible_workers(group)
    src=program(members,codes,workers)
    t=c.get_task(group['task'])
    assert t['parent']==group['parents'][0] and t['container']['image']==IMAGE
    assert t['script']['diff']==src and digest(src.encode())==group['source_sha256']
    if t['status'] in ('in_progress','completed'):
        assert t['last_worker'] in workers
        if workers == POOL_WORKERS and any(a['key']=='direct-ci-worker-admission' for a in t['execution'].get('artifacts',[])):
            from prepare_control_census import metadata_for
            a=metadata_for(t,'four-device-container-check')
            raw=c.read_artifact(a)
            assert digest(raw)==a['hash'] and len(raw)==a['content_size']
            evidence=json.loads(raw)
            assert evidence['worker']==t['last_worker'] and evidence['cuda_checks']==4
            assert len(evidence['devices'])==4 and all('3090' in name for name in evidence['devices'])
    return t
