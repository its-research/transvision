"""Group up to four historical raw/factor checks on one qualified four-card worker."""
import argparse
import ast
import fcntl
import json

from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once
from start_revised_raw_factors import POOLS
from start_revised_structure_causal import replace_once


def assignment(source):
    node, = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], 'id', '') == 'SPECS']
    spec, = ast.literal_eval(node.value)
    lines = source.splitlines(True)
    lines[node.lineno-1:node.end_lineno] = ['SPECS=__BATCH_MEMBERS__\n']
    return spec, ''.join(lines)


def placements():
    result = {}
    for path in ROOT.glob('historical-raw-batch-*.json'):
        batch = json.loads(path.read_bytes())
        placement = ROOT/f"historical-raw-placement-{batch['task']}.json"
        if placement.exists():
            extended = json.loads(placement.read_bytes())
            assert extended['original'] == batch['task'] and extended['original_sha256'] == batch['source_sha256']
            assert all(extended[k] == batch[k] for k in ('units','member_tasks'))
            fallback = ROOT/f"historical-raw-fallback-{batch['task']}.json"
            if fallback.exists():
                route=json.loads(fallback.read_bytes())
                assert route['failed_task']==extended['task'] and route['restored']==batch
            else:
                batch = extended
        for unit in batch['units']:
            assert unit not in result
            result[unit] = batch
    return result


def include_tested_quartet(c, parent, batch, units, members):
    registration = json.loads((ROOT/'revised-3090-admission-task.json').read_bytes())
    probe = c.get_task(registration['task'])
    assert probe['status'] == 'completed' and probe['container']['image'] == batch['container']['image']
    assert digest(probe['script']['diff'].encode()) == registration['source_sha256']
    art = metadata_for(probe,'semantic-worker-admission')
    raw = c.read_artifact(art)
    assert len(raw) == art['content_size'] and digest(raw) == art['hash']
    admission = json.loads(raw)
    worker = admission['worker']
    assert worker == probe['last_worker'] == '10.100.34.27-3090:gpu4,5,6,7'
    assert admission['passes_current_worker_space_gate'] and admission['devices'] == ['NVIDIA GeForce RTX 3090'] * 4
    groups = tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7'))
    base = batch['script']['diff']
    src = replace_once(base,'assert worker in '+repr(groups),'assert worker in '+repr((*groups,worker)))
    pin = digest(src.encode())
    compile(src,'historical_raw_batch.py','exec')
    label = 'four units' if len(units)==4 else 'units'
    job = register_derived_task(c,parent,f'V2V historical raw {label} {units} '+pin[:14],'historical_raw_batch.py',src)
    save_once(ROOT/f"historical-raw-placement-{batch['id']}.json",encoded(dict(
        task=job['id'],source_sha256=pin,original=batch['id'],original_sha256=digest(base.encode()),
        units=units,member_tasks=members,admission_task=probe['id'],admission_sha256=art['hash'])))
    hosts = dict(POOLS)
    listeners = [w for w in c._api('workers.get_all',{})['workers'] if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))]
    from admit_3090_semantic_worker import quartet_available
    if {w['id'] for w in listeners if not w.get('task')} == {worker} and quartet_available(c,worker):
        hosts['GPU4-3090'] = worker.split(':')[0]
    return job, hosts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--units', type=int, nargs='+', required=True)
    ap.add_argument('--dispatch', action='store_true')
    ap.add_argument('--include-tested-3090', action='store_true')
    args = ap.parse_args()
    units = sorted(args.units)
    if units==[75,78]:
        from prepare_2080_pair_75_78 import main as prepare_pair
        prepare_pair(dispatch=args.dispatch)
        return
    assert 2 <= len(units) <= 4 and len(set(units)) == len(units)
    c = ClearML()
    specs, templates, members = [], [], []
    with (ROOT/'prepare_missing_historical_raw.py').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registered = placements()
        for n in units:
            if n in registered:
                assert registered[n]['units'] == units
            reg = json.loads((ROOT/f'historical-unit{n}-raw-task.json').read_bytes())
            original = c.get_task(reg['task'])
            assert original['status'] == 'created' and digest(original['script']['diff'].encode()) == reg['source_sha256']
            spec, template = assignment(original['script']['diff'])
            assert spec['unit'] == n and spec['review_sha256'] == reg['review_sha256']
            templates.append(template)
            specs.append(spec)
            members.append(reg['task'])
        seeds = sorted({spec['spec']['seed'] for spec in specs})
        required = ','.join(repr('seed'+str(seed)) for seed in seeds)
        common = []
        for spec, template in zip(specs, templates, strict=True):
            original = "requests_needed={'dependencies'," + repr('seed'+str(spec['spec']['seed'])) + "}"
            combined = "requests_needed={'dependencies'," + required + "}"
            common.append(replace_once(template, original, combined))
        assert len(set(common)) == 1
        src = replace_once(common[0], '__BATCH_MEMBERS__', repr(specs))
        src = replace_once(src, '    for pin in specs:\n', '''    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    upload_lock = Lock()
    def upload(*args, **kwargs):
        with upload_lock:
            return task.upload_artifact(*args, **kwargs)
    def run_one(pin):
''')
        start = src.index('    def run_one(pin):')
        end = src.index('    if errors:raise',start)
        src = src[:start] + src[start:end].replace('task.upload_artifact(', 'upload(') + '''    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        list(pool.map(run_one, specs))
''' + src[end:]
        placement_fields = {}
        previous = registered.get(units[0])
        if (previous is None and not args.include_tested_3090) or (previous and previous.get('tested_3090_groups')):
            from historical_worker_placement import POOL_WORKERS, checked_program
            src = checked_program(src)
            placement_fields['tested_3090_groups'] = list(POOL_WORKERS)
        sha = digest(src.encode())
        compile(src, 'historical_raw_batch.py', 'exec')
        parent = c.get_task(members[0])
        label = 'four units' if len(units)==4 else 'units'
        job = register_derived_task(c,parent,f'V2V historical raw {label} {units} '+sha[:14],
                                    'historical_raw_batch.py',src)
        save_once(ROOT/f'historical-raw-batch-{sha[:14]}.json',
                  encoded(dict(units=units,task=job['id'],source_sha256=sha,member_tasks=members,**placement_fields)))
        hosts = dict(POOLS)
        if placement_fields:
            hosts['GPU4-3090'] = POOL_WORKERS[0].split(':')[0]
        placement = ROOT/f"historical-raw-placement-{job['id']}.json"
        fallback = ROOT/f"historical-raw-fallback-{job['id']}.json"
        from admit_3090_semantic_worker import quartet_available
        worker='10.100.34.27-3090:gpu4,5,6,7'
        if (placement.exists() and not fallback.exists()) or (args.include_tested_3090 and not placement_fields and not fallback.exists() and quartet_available(c,worker)):
            assert job['status'] == 'created' and job['script']['diff'] == src
            job, hosts = include_tested_quartet(c,parent,job,units,members)
        print(units,job['id'],job['status'],flush=True)
        if args.dispatch and job['status']=='created':
            print('queue',enqueue_on_idle_four(c,job['id'],pool_hosts=hosts))


if __name__=='__main__':
    main()
