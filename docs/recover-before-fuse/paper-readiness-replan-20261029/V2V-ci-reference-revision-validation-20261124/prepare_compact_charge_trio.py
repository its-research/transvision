"""Prepare a scoped ClearML replacement for the three unfinished charge replays."""
import argparse
import ast
import base64
from datetime import datetime, timezone
import fcntl
import gzip
import json
import time

from prepare_a100_5_23_32_35 import assignment
from prepare_control_census import ClearML, ROOT, digest, encoded, idle_queue, register_derived_task, save_once
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

UNITS = (5, 23, 32)
HOST = '10.100.34.18-A100'
WORKERS = tuple(HOST + ':gpu' + ids for ids in ('0,1,2,3', '4,5,6,7'))
QUEUE = 'GPU4-A100'
ENTRY = 'compact_charge_trio.py'
PARENT = ROOT / 'a100-pending-quartets-20261127' / 'resumed.json'
COMPANION = ROOT / 'resumed-activation-task-fc14ee7d5ad5.json'
FIXED_COMPANION = ROOT / 'resumed-activation-task-01650cd79b63.json'
FIXED_TRIO_SHA = '6f23916da6c45098f0436aed4d8a831a1c5c127940a58c750bbad041b2df3deb'
DIRECTORY = ROOT / 'a100-pending-quartets-20261127'
UNIT35_KEYS = ('resumed-ci-admission', 'unit35-resumed-ci-review', 'unit35-steps')


def read(client, task):
    return client._api('tasks.get_by_id', {'task': task})['task']


def constant(source, name):
    return ast.literal_eval(ast.parse(assignment(source, name)).body[0].value)


def unit35_artifacts(task):
    records = {row['key']: row for row in task['execution'].get('artifacts', [])}
    assert set(UNIT35_KEYS) <= records.keys()
    return tuple(dict(key=key, bytes=records[key]['content_size'], sha256=records[key]['hash'])
                 for key in UNIT35_KEYS)


def check_unfinished(task):
    results = {artifact['key'] for artifact in task['execution'].get('artifacts', [])}
    assert not results.intersection(f'unit{unit}-activation-charges' for unit in UNITS)


def build(client, parent, *, empty_prefix_fix=False):
    registration = json.loads(PARENT.read_bytes())
    assert parent['id'] == registration['task'] and registration['units'] == [*UNITS, 35]
    parent_source = parent['script']['diff']
    assert digest(parent_source.encode()) == registration['source_sha256']
    lane = constant(parent_source, 'CHARGE_SOURCE')
    assert constant(lane, 'UNITS') == UNITS
    files = constant(lane, 'FILES')

    profile = json.loads(COMPANION.read_bytes())
    companion = client.get_task(profile['task'])
    source = companion['script']['diff']
    assert companion['script']['entry_point'] == 'compact_charge_quartet.py'
    assert digest(source.encode()) == profile['source_sha256']
    assert constant(source, 'UNITS') == (14, 41, 50, 59)
    assert companion['container']['image'] == parent['container']['image']
    shared = constant(source, 'FILES')
    for name in ('replay_activation_charges.py', 'scan_ci_state_charges.py', 'charge_rank_steps.py'):
        assert shared[name] == files[name]
    for unit in UNITS:
        name = f'unit{unit}.json'
        spec = json.loads(gzip.decompress(base64.b64decode(files[name][1], validate=True)))
        assert spec['case']['unit'] == unit and spec['database']['sha256'] == spec['database_sha256']
        for interval in spec['intervals']:
            assert shared[interval['forest_path']] == files[interval['forest_path']]
            assert files[interval['forest_path']][0] == interval['forest_sha256']
    for name in ('compact_charge_history.py', 'compact_charge_engine.py',
                 'charge_branch_cache.py', 'quartet_resources.py'):
        packed = shared[name]
        raw = gzip.decompress(base64.b64decode(packed[1], validate=True))
        assert digest(raw) == packed[0]
        if name == 'compact_charge_history.py' and empty_prefix_fix:
            marker = '            offset = (h-start)*4'
            fixed = replace_once(raw.decode(), marker, """            # The frozen forest reserves handle 0 for the empty prefix.
            if h == 0:
                if (parent, root, prev, depth) != (None, None, None, 0):
                    raise ValueError('Invalid empty prefix')
                continue
            if root is None:
                raise ValueError(f'Missing root at prefix {h}')
            offset = (h-start)*4""")
            raw = fixed.encode()
            packed = digest(raw), base64.b64encode(gzip.compress(raw, mtime=0)).decode()
        if name == 'compact_charge_engine.py':
            engine = replace_once(raw.decode(), 'WIDTH = 16',
                                  "WIDTH = int(os.environ['RBF_CHARGE_PROCESSES'])\nassert 8 <= WIDTH <= 32")
            engine = replace_once(engine, 'from charge_branch_cache import ReusedBranches',
                                  'from charge_rank_steps import CachedComponent')
            engine = replace_once(engine, "cls = ReusedBranches if mode=='old' else CompactHistory",
                                  "cls = CachedComponent if mode=='old' else CompactHistory")
            raw = engine.encode()
            packed = digest(raw), base64.b64encode(gzip.compress(raw, mtime=0)).decode()
        compile(raw, name, 'exec')
        files[name] = packed

    header = lane[:lane.index('def run_unit(')]
    header = replace_once(header, assignment(header, 'FILES'), f'FILES = {files!r}')
    header = replace_once(header, assignment(header, 'WORKERS'), f'WORKERS = {WORKERS!r}')
    functions = {n.name: ast.get_source_segment(source, n) for n in ast.parse(source).body
                 if isinstance(n, ast.FunctionDef)}
    helpers = '\n\n'.join(functions[n] for n in ('engine', 'prepare_unit', 'publish'))
    main = lane[lane.index('def main():'):lane.index('        for name,(sha,b64) in FILES.items():')]
    main = replace_once(main, '    task = shared_task', '    task = Task.init()')
    main = replace_once(main, '    assert worker in WORKERS', '    assert worker in WORKERS and UNITS == PARALLEL_UNITS')
    parent_pins = unit35_artifacts(parent)
    constants = f'PARALLEL_UNITS={UNITS!r}\nPRIOR_TASK={parent["id"]!r}\nUNIT35={parent_pins!r}\n'
    adapter = (ROOT / 'compact_charge_trio_worker.py').read_text()
    program = constants + header + helpers + '\n\n' + adapter + '\n\n' + main
    program += "        execute(task,worker,root)\n\nif __name__=='__main__':\n    main()\n"
    compile(program, ENTRY, 'exec')
    require_batch(dict(name='V2V compact charge 5 23 32', script=dict(diff=program)))
    return program


def receipt(client, task, key):
    meta, = [row for row in task['execution'].get('artifacts', []) if row['key'] == key]
    raw = client.read_artifact(meta)
    assert len(raw) == meta['content_size'] and digest(raw) == meta['hash']
    return json.loads(raw), meta['hash']


def companion_control(client, reference=COMPANION):
    reg = json.loads(reference.read_bytes())
    job = read(client, reg['task'])
    assert job['status'] in ('in_progress', 'completed')
    assert job['parent'] == reg['parent']
    assert job['script']['entry_point'] == 'compact_charge_quartet.py'
    assert tuple(reg['units']) == (14, 41, 50, 59) and job['last_worker'] in reg['workers']
    assert digest(job['script']['diff'].encode()) == reg['source_sha256']
    control, pin = receipt(client, job, 'quartet-charge-control')
    assert control['task'] == job['id'] and control['worker'] == job['last_worker']
    assert control['full_unit_acceptance'] is False
    assert set(map(int, control['units'])) == {14, 41, 50, 59}
    for result in control['units'].values():
        assert all(result['old'][key] == result['new'][key] for key in ('component', 'activations', 'charges', 'proof'))
        assert result['new']['charges'] > 0 and result['new']['activations'] >= 12
    return dict(task=job['id'], sha256=pin)


def verify(client, job, reg):
    parent_id = json.loads(PARENT.read_bytes())['task']
    assert job['id'] == reg['task'] and job['parent'] == reg['parent'] == parent_id
    assert tuple(reg['units']) == UNITS and reg['workers'] == list(WORKERS)
    assert job['script']['entry_point'] == ENTRY
    body = job['script']['diff'].encode()
    pin = reg['source_sha256']
    assert digest(body) == pin and body == (DIRECTORY / f'compact-trio-{pin}.py').read_bytes()


def verify_controls(client, job, units, inputs):
    assert tuple(units) == UNITS
    source = job['script']['diff']
    registration = ROOT / f'resumed-activation-task-{digest(source.encode())[:12]}.json'
    verify(client, job, json.loads(registration.read_bytes()))
    control, pin = receipt(client, job, 'trio-charge-control')
    prior, prior_pin = receipt(client, job, 'unit35-prior-artifact-readback')
    assert prior_pin == control['unit35_readback_sha256']
    assert prior['prior_task'] == constant(source, 'PRIOR_TASK')
    assert prior['artifacts'] == list(constant(source, 'UNIT35'))
    assert prior['all_sha256_verified'] is True and prior['reused_for_recompute'] is False
    assert control['task'] == job['id'] and control['worker'] == job['last_worker'] in WORKERS
    assert control['full_unit_acceptance'] is False
    assert set(map(int, control['units'])) == set(units)
    width = control['processes_per_unit']
    assert type(width) is int and 8 <= width <= 32
    assert control['admission']['processes_per_unit'] == width
    for unit in units:
        result = control['units'][str(unit)]
        manifest = (inputs / f'unit{unit}.json').read_bytes()
        assert result['manifest'] == digest(manifest)
        assert result['database_sha256'] == json.loads(manifest)['database_sha256']
        assert all(result['old'][key] == result['new'][key] for key in ('component', 'activations', 'charges', 'proof'))
        assert len(bytes.fromhex(result['new']['proof'])) == 32
        assert result['new']['charges'] > 0 and result['new']['activations'] >= 12
    return width, (pin, control)


def plan(parent, body):
    pin = digest(body)
    save_once(DIRECTORY / f'compact-trio-{pin}.py', body)
    print(json.dumps(dict(source_bytes=len(body), source_sha256=pin, old_task=parent['id'],
                          units=UNITS, unit35=unit35_artifacts(parent))), flush=True)
    return pin


def publish_source(client, parent, body, approved):
    pin = plan(parent, body)
    assert approved == pin
    parent_id = parent['id']
    worker = parent.get('last_worker')
    with (ROOT / 'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fresh = read(client, parent_id)
        assert fresh['status'] == 'in_progress' and worker in WORKERS and fresh['last_worker'] == worker
        check_unfinished(fresh)
        assert unit35_artifacts(fresh) == unit35_artifacts(parent)
        peers = client._api('workers.get_all', {})['workers']
        occupied, = [peer for peer in peers if peer['id'] == worker]
        assert occupied['task']['id'] == parent_id
        assert 0 <= (datetime.now(timezone.utc) - datetime.fromisoformat(occupied['last_report_time'])).total_seconds() <= 120
        q, = [q for q in client._api('queues.get_all', {'page_size': 200})['queues'] if q['name'] == QUEUE]
        assert not q.get('entries')
        assert any(x['id'] == q['id'] for x in occupied.get('queues', []))
        job = register_derived_task(client, fresh, 'V2V compact charge 5 23 32 ' + pin[:14], ENTRY, body.decode())
        assert job['status'] == 'created' and job['container']['image'] == fresh['container']['image']
        result = dict(task=job['id'], parent=parent_id, units=list(UNITS), workers=list(WORKERS),
                      compact_charge_trio=True, source_sha256=pin, image=job['container']['image'],
                      prior_artifacts=unit35_artifacts(fresh))
        verify(client, job, result)
        save_once(ROOT / f'resumed-activation-task-{pin[:12]}.json', encoded(result))
    print('registered and verified', job['id'], flush=True)
    return result


def release(client, registration):
    pin = registration['source_sha256']
    control = companion_control(client, FIXED_COMPANION if pin == FIXED_TRIO_SHA else COMPANION)
    parent_id = registration['parent']
    job = read(client, registration['task'])
    verify(client, job, registration)
    assert job['status'] == 'created'
    with (ROOT / 'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        intention = DIRECTORY / f'compact-trio-{pin}-stop-request.json'
        assert not intention.exists(), 'Stop has already been requested for this replacement'
        fresh = read(client, parent_id)
        worker = fresh['last_worker']
        assert fresh['status'] == 'in_progress' and worker in WORKERS
        check_unfinished(fresh)
        assert list(unit35_artifacts(fresh)) == registration['prior_artifacts']
        active, = [p for p in client._api('workers.get_all', {})['workers'] if p['id'] == worker]
        assert active['task']['id'] == parent_id
        assert 0 <= (datetime.now(timezone.utc) - datetime.fromisoformat(active['last_report_time'])).total_seconds() <= 120
        queue, = [q for q in client._api('queues.get_all', {'page_size': 200})['queues'] if q['name'] == QUEUE]
        assert not queue.get('entries')
        save_once(intention, encoded(dict(task=parent_id, replacement=job['id'],
                                          control=control,
                                          checked_at=datetime.now(timezone.utc).isoformat())))
        print('stopping predecessor', client._api('tasks.stop', dict(task=parent_id, force=False)), flush=True)
    for _ in range(30):
        with (ROOT / 'sample-task-registration.json').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = read(client, parent_id)
            if old['status'] not in ('in_progress', 'stopped'):
                raise ValueError(f"Predecessor changed state: {old['status']}")
            queues = client._api('queues.get_all', {'page_size': 200})['queues']
            peers = client._api('workers.get_all', {})['workers']
            queue = idle_queue(queues, peers, datetime.now(timezone.utc), pool_hosts={QUEUE: HOST})
            if old['status'] == 'stopped' and queue and not any(
                    (p.get('task') or {}).get('id') == parent_id for p in peers):
                check_unfinished(old)
                assert list(unit35_artifacts(old)) == registration['prior_artifacts']
                assert read(client, job['id'])['status'] == 'created'
                assert client._api('tasks.enqueue', dict(task=job['id'], queue=queue))['queued'] == 1
                print('queued replacement', job['id'], QUEUE, flush=True)
                return
        time.sleep(2)
    raise TimeoutError(f"Replacement {job['id']} is registered. The predecessor or physical worker has not released.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--approved-sha')
    actions.add_argument('--release-sha')
    parser.add_argument('--empty-prefix-fix', action='store_true')
    opts = parser.parse_args()
    client = ClearML()
    if opts.release_sha is not None:
        registration = json.loads((ROOT / f'resumed-activation-task-{opts.release_sha[:12]}.json').read_bytes())
        assert opts.release_sha == registration['source_sha256']
        return release(client, registration)
    parent = read(client, json.loads(PARENT.read_bytes())['task'])
    check_unfinished(parent)
    body = build(client, parent, empty_prefix_fix=opts.empty_prefix_fix).encode()
    if opts.approved_sha is None:
        plan(parent, body)
    else:
        publish_source(client, parent, body, opts.approved_sha)


if __name__ == '__main__':
    main()
