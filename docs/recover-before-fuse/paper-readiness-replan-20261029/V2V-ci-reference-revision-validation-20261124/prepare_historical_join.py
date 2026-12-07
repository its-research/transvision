"""Join six independently regenerated historical reports to their verified unchanged archive."""
import argparse
import ast
import fcntl
import json

from collect_revised_unit_receipts import FLAGS
from join_direct_historical_receipts import historical_source
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_direct_ci_batches import CATALOG, CATALOG_SHA
from prepare_revised_join import PARENT, build
from start_revised_raw_factors import POOLS
from start_revised_structure_causal import replace_once
from rolling_direct_ci import POOL_WORKERS


def allow_both_3090_groups(source):
    marker = "'10.100.34.27-3090:gpu4,5,6,7') and not sys.flags.optimize"
    code = replace_once(source, marker, repr(POOL_WORKERS[1]) + ',' + repr(POOL_WORKERS[0]) +
                        ") and not sys.flags.optimize" + """
    if worker in """ + repr(POOL_WORKERS) + """:
        import torch
        assert Task.get_task(task_id=task.id).data.last_worker == worker
        assert torch.cuda.device_count() == 4
        devices = [torch.cuda.get_device_name(i) for i in range(4)]
        assert all('3090' in name for name in devices)
        assert all(torch.ones(1, device=f'cuda:{i}').item() == 1 for i in range(4))
        assert task.upload_artifact('four-device-container-check',
            dict(worker=worker, devices=devices, cuda_checks=4), wait_on_upload=True)""")
    compile(code, 'join_historical.py', 'exec')
    return code


def source_ready(task, unit):
    if task['status'] == 'completed':
        return True
    path = ROOT/'a100-pending-quartets-20261127/historical-optimized.json'
    if task['status'] != 'in_progress' or not path.is_file():
        return False
    group = json.loads(path.read_bytes())
    if task['id'] != group['task'] or unit not in group['units']:
        return False
    assert digest(task['script']['diff'].encode()) == group['source_sha256']
    assert task['last_worker'] in group['eligible_workers'] and task['parent'] == group['parent']
    # The pinned quartet publishes each independent result only after that
    # subprocess succeeded and the immutable database was hashed again.
    artifacts = {a['key'] for a in task['execution'].get('artifacts', [])}
    stages = ('structure', 'causal', 'conditional_action_search', 'fresh_state')
    return all(f'unit{unit}-independent-{s}' in artifacts and f'unit{unit}-{s}-log' in artifacts for s in stages)


def prepare(c, n):
    assert digest(CATALOG.read_bytes()) == CATALOG_SHA
    row,review = historical_source(c,n)
    group_path = ROOT/'a100-pending-quartets-20261127/historical-optimized.json'
    grouped = n in (44,71,75,78) and group_path.exists()
    if grouped:
        from optimize_historical_quartet import BASE_PIN, UNITS
        from queue_pending_a100_quartets import statement
        from collect_revised_coverage import document
        group = json.loads(group_path.read_bytes())
        original = json.loads(group_path.with_name('historical.json').read_bytes())
        assert tuple(group['units']) == UNITS and group['parent'] == original['task']
        task = c.get_task(group['task'])
        assert task['parent'] == original['task'] and digest(c.get_task(task['parent'])['script']['diff'].encode()) == BASE_PIN
        program = task['script']['diff']
        assert digest(program.encode()) == group['source_sha256']
        def constant(name):
            return ast.literal_eval(ast.parse(statement(program,name)).body[0].value)
        assert constant('PARALLEL_UNITS') == UNITS and constant('SPECS') == group['specs']
        assert constant('PROFILE_REF') == group['profile']
        member, = [spec for spec in group['specs'] if spec['unit'] == n]
        assert member['producer'] == row['producer'] and member['archive'] == row['archive']
        if not source_ready(task,n):
            print('unit', n, 'quartet', task['status'], flush=True)
            return None
        plan,_ = document(c,task,'quartet-resource-plan')
        assert plan['worker'] == task['last_worker'] and plan['worker'] in group['eligible_workers']
        assert plan['profile'] == group['profile'] and tuple(plan['units']) == UNITS
        semantic = fresh = dict(unit=n, task=task['id'], source_sha256=group['source_sha256'],
                                raw_task=member['readback']['task'], readback=member['readback'],
                                review_sha256=member['review'])
        lock_path = group_path
    else:
        registrations = {}
        for label in ('semantic', 'fresh-state'):
            path = ROOT/f'historical-unit{n}-{label}-task.json'
            if not path.exists():
                return None
            registrations[label] = json.loads(path.read_bytes())
        semantic, fresh = registrations.values()
        lock_path = ROOT/f'historical-unit{n}-fresh-state-task.json'
    assert all(semantic[k] == fresh[k] for k in ('unit','raw_task','readback','review_sha256'))
    assert semantic['unit'] == n
    _, review_task, review_sha = review
    assert review_sha == semantic['review_sha256']
    raw = c.get_task(semantic['raw_task'])
    assert raw['status'] == 'completed'
    routes = {k:raw['id'] if k in ('raw','factors') else fresh['task'] if k=='fresh_state' else semantic['task']
              for k in FLAGS}
    tasks = {tid:c.get_task(tid) for tid in set(routes.values())}
    pins = {k:digest(tasks[tid]['script']['diff'].encode()) for k,tid in routes.items()}
    assert pins['structure']==semantic['source_sha256'] and pins['fresh_state']==fresh['source_sha256']
    revision = digest((ROOT/'project-acceptance-reference.json').read_bytes())
    spec = dict(row['case'],unit=n,producer=row['producer'],archive=row['archive'],
                factor_rows=row['case']['expected_original_factor_rows'])
    parent = c.get_task(PARENT)
    hist = dict(review_task=review_task['id'],review_sha256=review_sha,readback=semantic['readback'])
    if grouped:
        loop, = [node for node in ast.walk(ast.parse(program)) if isinstance(node,ast.For)
                 and ast.unparse(node.target) == '(name, text)']
        hist['quartet_files'] = ast.literal_eval(loop.iter.func.value)
    src = build(parent['script']['diff'],spec,routes,pins,revision,historical=hist)
    missing = [k for k,tid in routes.items() if f'unit{n}-independent-{k}' not in
               {a['key'] for a in tasks[tid]['execution'].get('artifacts',[])}]
    print('unit',n,'missing',missing,flush=True)
    if missing or any(not source_ready(t,n) for t in tasks.values()):
        return None
    from historical_worker_placement import verify_worker
    for item in (semantic, fresh):
        verify_worker(c, tasks[item['task']], item)
    registration = ROOT/f'historical-unit{n}-join-task.json'
    with lock_path.open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = json.loads(registration.read_bytes()) if registration.exists() else None
        placement = {}
        if n==52:
            src=replace_once(src,"'10.100.34.27-3090:gpu4,5,6,7') and not sys.flags.optimize","'10.100.34.130-5090:gpu0,1,2,3','10.100.34.130-5090:gpu4,5,6,7') and not sys.flags.optimize")
            placement['validated_join_pool']='GPU4-5090'
        elif previous is None or previous.get('tested_3090_groups'):
            if previous is not None:
                assert previous['tested_3090_groups'] == list(POOL_WORKERS)
            placement['tested_3090_groups'] = list(POOL_WORKERS)
            src = allow_both_3090_groups(src)
        sha = digest(src.encode())
        name = f'V2V historical unit{n} strict join '+sha[:14]
        if previous is None:
            task = register_derived_task(c,parent,name,'join_historical.py',src)
        else:
            task = c.get_task(previous['task'])
            assert task['id'] == previous['task'] and task['parent'] == parent['id']
            assert task['project'] == parent['project'] and task['name'] == name
            assert previous['source_sha256'] == sha and task['script']['diff'] == src
            assert task['script']['entry_point'] == 'join_historical.py'
        save_once(registration,encoded(dict(unit=n,task=task['id'],parent=PARENT,
            source_sha256=sha,reference_sha256=revision,review_sha256=review_sha,readback=semantic['readback'],**placement)))
    return task


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit',type=int,required=True)
    parser.add_argument('--dispatch',action='store_true')
    args=parser.parse_args()
    c=ClearML()
    task=prepare(c,args.unit)
    if task and task['status']=='created' and args.dispatch:
        hosts = {'GPU4-A100':POOLS['GPU4-A100']}
        reg = json.loads((ROOT/f'historical-unit{args.unit}-join-task.json').read_bytes())
        if reg.get('tested_3090_groups') == list(POOL_WORKERS):
            hosts['GPU4-3090'] = POOL_WORKERS[0].split(':')[0]
        if args.unit==52:hosts={'GPU4-5090':'10.100.34.130-5090'}
        print(enqueue_on_idle_four(c,task['id'],pool_hosts=hosts))
