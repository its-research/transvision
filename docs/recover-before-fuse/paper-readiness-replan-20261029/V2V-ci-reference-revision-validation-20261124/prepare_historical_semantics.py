"""Continue the frozen semantic checks for a historical unit with unchanged CI."""
import argparse
import ast
import fcntl
import json

from collect_revised_unit_receipts import FLAGS, fetch
from join_direct_historical_receipts import historical_source
from prepare_control_census import (
    ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once,
)
from prepare_direct_ci_batches import CATALOG, CATALOG_SHA
from start_revised_raw_factors import POOLS
from start_revised_structure_causal import PARENT, replace_once


def build(parent, row, prior, readback):
    assert digest(parent.encode()) == '7dd2061e3fef4be5f0bcde3b8c59e6e9f0411e87aa74b89fa59fae91fcdceaab'
    spec = {k: row[k] for k in ('unit', 'producer', 'archive')}
    node, = [n for n in ast.parse(parent).body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], 'id', '') == 'SPECS']
    lines = parent.splitlines(True)
    lines[node.lineno-1:node.end_lineno] = ['SPECS=' + repr([spec]) + '\n']
    source = ''.join(lines)
    workers = tuple(host + ':' + cards for host in POOLS.values() for cards in ('gpu0,1,2,3', 'gpu4,5,6,7'))
    for old, new in [
        ('67175ab3dbe149a59d77606a8b710e8e', prior),
        ("'%n,q);r=json", "'%n,q," + repr(readback) + ");r=json"),
        ("'unit%d-complete-resume'%n,a,spec['archive']", "spec['archive']['key'],a,spec['archive']"),
        ("('causal','conditional_action_search')", "('structure','causal','conditional_action_search')"),
        ("('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7')", repr(workers)),
    ]:
        source = replace_once(source, old, new)
    compile(source, 'historical_semantics.py', 'exec')
    return source


def build_fresh(parent, row, prior, pin, review_sha):
    from build_revised_fresh import sources
    src = build(parent, row, prior, pin)
    files = sources()
    files.pop('revised_fresh_driver.py')
    files['historical_fresh_driver.py'] = (ROOT/'historical_fresh_driver.py').read_text()
    for name, body in files.items():
        compile(body, name, 'exec')
    src = replace_once(src, '    for spec in SPECS:', '    for name,text in ' + repr(files)
                      + ".items(): (root/name).write_text(text)\n    for spec in SPECS:")
    src = replace_once(src, "('structure','causal','conditional_action_search')", "('fresh_state',)")
    revision = digest((ROOT/'project-acceptance-reference.json').read_bytes())
    args = ("                    args=[str(root/'historical_fresh_driver.py'),'--database',str(db),"
            "'--database-sha256',p['sha256'],'--output',str(out),'--readback',str(q),"
            "'--manifest',pinhash,'--sequence'," + repr(row['case']['sequence_id']) +
            ",'--reference'," + repr(revision) + ",'--review'," + repr(review_sha) + "]")
    start = src.index("                    args=[str(v/'run_frozen_semantic_check.py')")
    end = src.index("                    with log.open(",start)
    src = src[:start] + args + '\n' + src[end:]
    compile(src, 'historical_fresh.py', 'exec')
    return src


def verified_inputs(c,n,batch):
    assert digest(CATALOG.read_bytes()) == CATALOG_SHA
    reg = json.loads((ROOT/f'historical-unit{n}-raw-task.json').read_bytes())
    row,review = historical_source(c,n)
    prior = c.get_task(reg['task'])
    assert digest(prior['script']['diff'].encode()) == reg['source_sha256']
    if batch:
        assert prior['status'] == 'created' and batch['member_tasks'][batch['units'].index(n)] == prior['id']
        prior = c.get_task(batch['task'])
        assert prior['parent'] == batch['member_tasks'][0]
        assert digest(prior['script']['diff'].encode()) == batch['source_sha256']
    assert reg['unit'] == n and reg['archive'] == row['archive'] and reg['database'] == row['database']
    if prior['status'] != 'completed':
        print(n, 'awaiting raw and factor checks', prior['status'])
        return
    if batch:
        from historical_worker_placement import verify_worker
        verify_worker(c, prior, batch)
        if 'processes_per_unit' in batch:
            assert batch['worker'] == prior['last_worker']
    _, review_task, review_sha = review
    assert review_sha == reg['review_sha256']
    directory = ROOT/'revised-receipt-readbacks'
    def receipt(kind):
        return fetch(c, prior, f'unit{n}-independent-{kind}', directory)
    readback, pin = receipt('archive-readback')
    case = row['case']
    assert readback['archive'] == row['archive'] and readback['producer'] == row['producer']
    assert all(readback['database'][k] == v for k,v in row['database'].items())
    assert readback['all_event_ids_and_serialized_outputs_verified'] is True and readback['unit'] == n
    assert readback['prior_ci_review_sha256'] == review_sha and readback['prior_ci_review_task'] == review_task['id']
    assert (readback['events'],readback['factor_rows']) == (case['events'],case['expected_original_factor_rows'])
    raw, raw_pin = receipt('raw')
    factors, _ = receipt('factors')
    for kind, result in [('raw', raw), ('factors', factors)]:
        assert all(result[key] is True for key in FLAGS[kind])
        assert all(result[k] == case[k] for k in ('sequence_id','delay_us','seed'))
        assert result['database_sha256'] == row['database']['sha256'] and result['rows'] == readback['factor_rows']
        if batch and 'processes_per_unit' in batch:
            execution = result['parallel_execution']
            width = batch['processes_per_unit']
            assert execution['unit'] == n and execution['stage'] == kind and execution['processes'] == width
            assert len(execution['pids']) == len(set(execution['pids'])) == width
            counts = execution['rows_by_rank']
            assert len(counts) == width and all(isinstance(c,int) and c > 0 for c in counts)
            assert sum(counts) == result['rows']
    assert raw['events'] == readback['events'] and factors['raw_report_sha256'] == raw_pin['sha256']
    assert factors['checkpoint_sha256'] == case['checkpoint_sha256'] and factors['atol'] == factors['rtol'] == 1e-4
    return row,prior['id'],pin,review_sha


def parallel_group(parent, inputs, fresh):
    """Stage the frozen inputs once and use the singleton verifier for each case."""
    templates = []
    specs = []
    for row,prior,pin,review in inputs:
        spec = {k:row[k] for k in ('unit','producer','archive')}
        src = build_fresh(parent,row,prior,pin,review) if fresh else build(parent,row,prior,pin)
        src = replace_once(src,'SPECS='+repr([spec]),'SPECS=__GROUP_CASES__')
        src = replace_once(src,"'%n,q,"+repr(pin)+");r=json","'%n,q,spec['readback']);r=json")
        spec['readback'] = pin
        if fresh:
            src = replace_once(src,"'--sequence',"+repr(row['case']['sequence_id']),"'--sequence',spec['sequence']")
            src = replace_once(src,"'--review',"+repr(review),"'--review',spec['review']")
            spec.update(sequence=row['case']['sequence_id'],review=review)
        templates.append(src)
        specs.append(spec)
    assert 2<=len(inputs)<=4 and len(inputs)==len({s['unit'] for s in specs}) and len(set(templates))==1
    src = replace_once(templates[0], '__GROUP_CASES__', repr(specs))
    # Forward each verifier's existing progress records while retaining its complete local log.
    cutover = ROOT.parent/'V2V-fresh-state-multicore-20261125'
    registered = json.loads((cutover/'cpu4-batches.json').read_bytes())
    batch = next(row for row in registered['batches'] if row['units']==[5,23,32,77])
    worker = (cutover/'cpu4-a100-5-23-32-77.py').read_text()
    assert digest(worker.encode())==batch['source_sha256']
    forward, = [node for node in ast.parse(worker).body if getattr(node,'name','')=='cpu4_stream']
    src = replace_once(src,'def run_semantics(task,root):',ast.get_source_segment(worker,forward)+'\n\ndef run_semantics(task,root):')
    src = replace_once(src,"with log.open('xb') as f:rc=subprocess.run([sys.executable,'-Bu',*args],env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode",
                       "rc=cpu4_stream(args,env,d,log,n,k)")
    # Share the original worker's cgroup-aware admission and unit-local execution.
    original = (ROOT.parent/'V2V-fresh-state-multicore-20261125'/'original-worker.py').read_text()
    assert digest(original.encode()) == '6323d40ac625f1de6c2ef80a0b20949106d79bc0232bc8e10c54e28990d27ee2'
    gates = original[original.index('    gib = 1024**3'):original.index('    if errors:raise RuntimeError(errors)')]
    assert gates.count('executor.submit(run_unit, spec)') == 1
    slots = 4 if fresh else 1
    gates = replace_once(gates, '    assert cpus >= width and available >= (4 + 8*width)*gib', f"""    quota = Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    period = Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if quota.is_file() and period.is_file() and int(quota.read_text()) > 0:
        cpus = min(cpus,int(quota.read_text()) // int(period.read_text()))
    assert cpus >= {slots}*width and available >= (4 + {8*slots}*width)*gib""")
    src = replace_once(src, '    for spec in SPECS:', """    from threading import Lock
    publish_lock = Lock()
    def publish(*args, **kwargs):
        with publish_lock:
            return task.upload_artifact(*args, **kwargs)
    def run_unit(spec):""")
    a = src.index('    def run_unit(spec):')
    b = src.index('    if errors:raise RuntimeError(errors)',a)
    src = src[:a]+src[a:b].replace('task.upload_artifact(', 'publish(')+gates+src[b:]
    compile(src,'historical_group.py','exec')
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit', type=int, required=True)
    parser.add_argument('--dispatch', action='store_true')
    parser.add_argument('--fresh-state', action='store_true')
    args = parser.parse_args()
    n = args.unit
    if n==52:
        from prepare_unit52_checks import main as prepare52
        prepare52(dispatch=args.dispatch)
        return
    from prepare_resumed_archive_readbacks import UNITS as RESUMED_ARCHIVES
    if n in RESUMED_ARCHIVES:
        c = ClearML()
        if args.fresh_state:
            from prepare_resumed_fresh import prepare
            prepare(c,n,args.dispatch)
        else:
            from prepare_resumed_raw_factors import prepare
            prepare(c,semantics=True,dispatch=args.dispatch)
        return
    from prepare_historical_raw_batch import placements
    batch = placements().get(n)
    units = batch['units'] if batch else [n]
    c = ClearML()
    with (ROOT/'prepare_historical_semantics.py').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        inputs = []
        for unit in units:
            case = verified_inputs(c,unit,batch)
            if not case:
                return
            inputs.append(case)
        parent = c.get_task(PARENT)
        row,prior,pin,review = inputs[0]
        if len(inputs)>1:
            source = parallel_group(parent['script']['diff'], inputs,args.fresh_state)
        elif args.fresh_state:
            source = build_fresh(parent['script']['diff'],row,prior,pin,review)
        else:
            source = build(parent['script']['diff'],row,prior,pin)
        label,entry,name = (('fresh-state','historical_fresh.py','four process fresh state') if args.fresh_state
                            else ('semantic','historical_semantics.py','three semantic checks'))
        hosts = dict(POOLS)
        if batch and 'admission_sha256' in batch:
            raw_job = c.get_task(batch['task'])
            assert raw_job['status']=='completed' and raw_job['container']['image']==parent['container']['image']
            worker = '10.100.34.27-3090:gpu4,5,6,7'
            if raw_job['last_worker']==worker:
                workers = tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7'))
                source = replace_once(source,'assert worker in '+repr(workers),'assert worker in '+repr((*workers,worker)))
                listeners = [w for w in c._api('workers.get_all',{})['workers']
                             if any(q['name']=='GPU4-3090' for q in w.get('queues',[]))]
                from admit_3090_semantic_worker import quartet_available
                if {w['id'] for w in listeners if not w.get('task')} == {worker} and quartet_available(c,worker):
                    hosts['GPU4-3090'] = worker.split(':')[0]
        placement_fields = {}
        registration_path = ROOT/f'historical-unit{n}-{label}-task.json'
        previous = json.loads(registration_path.read_bytes()) if registration_path.exists() else None
        if (batch and batch.get('tested_3090_groups')) or (previous and previous.get('tested_3090_groups')):
            from historical_worker_placement import POOL_WORKERS, checked_program
            source = checked_program(source)
            placement_fields['tested_3090_groups'] = list(POOL_WORKERS)
            hosts['GPU4-3090'] = POOL_WORKERS[0].split(':')[0]
        sha = digest(source.encode())
        scope = f'unit{n}' if len(inputs)==1 else f'units {units}'
        job = register_derived_task(c,parent,f'V2V historical {scope} {name} '+sha[:14],entry,source)
        for row,prior,pin,review in inputs:
            unit = row['unit']
            save_once(ROOT/f'historical-unit{unit}-{label}-task.json',encoded(dict(unit=unit,task=job['id'],
                      source_sha256=sha,raw_task=prior,readback=pin,review_sha256=review,**placement_fields)))
        print(units,job['id'],job['status'])
        if args.dispatch and job['status']=='created':
            print('queue',enqueue_on_idle_four(c,job['id'],pool_hosts=hosts))


if __name__ == '__main__':
    main()
