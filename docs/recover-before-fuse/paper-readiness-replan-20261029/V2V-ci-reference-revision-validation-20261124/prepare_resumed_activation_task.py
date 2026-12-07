"""Register or dispatch the three resumed archive charge audits on an idle four-card pool."""
import argparse
import ast
import base64
import gzip
import json
from prepare_control_census import (
    ClearML, ROOT, WORKER, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once,
)
from prepare_direct_ci_batches import IMAGE, PARENT, PARENT_SHA, POOLS, WORKERS

UNITS = (50,59,68)
FOUR_UNIT_BATCH = (14,41,50,59)
L40S_WORKERS = tuple('10.100.35.121-L40S:'+cards for cards in ('gpu0,1,2','gpu3,4,5'))
ENTRY = 'review-resumed-activation-charges.py'


def source(units=UNITS):
    inputs = ROOT/'resumed-activation-inputs'
    paths = [ROOT/'replay_activation_charges.py',ROOT/'scan_ci_state_charges.py']
    if tuple(units)==FOUR_UNIT_BATCH:
        paths.append(ROOT/'parallel_activation_charges.py')
    for unit in units:
        p = inputs/f'unit{unit}.json'
        spec = json.loads(p.read_bytes())
        assert spec['case']['unit'] == unit and spec['database']['sha256'] == spec['database_sha256']
        paths.append(p)
        for row in spec['intervals']:
            f = inputs/row['forest_path']
            assert f.parent == inputs and digest(f.read_bytes()) == row['forest_sha256']
            paths.append(f)
    files = {}
    for f in sorted(set(paths)):
        raw = f.read_bytes()
        files[f.name] = digest(raw),base64.b64encode(gzip.compress(raw,mtime=0)).decode()
    tree = ast.parse(WORKER)
    header = [ast.get_source_segment(WORKER,n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))
              or isinstance(n,ast.FunctionDef) and n.name=='checked_download']
    program = '\n'.join(header+[f'FILES = {files!r}',f'UNITS = {units!r}',f'WORKERS = {WORKERS!r}',
                               (ROOT/'resumed_activation_worker.py').read_text()])
    if tuple(units)==(77,):
        from historical_worker_placement import checked_program
        from start_revised_structure_causal import replace_once
        program=replace_once(program,'assert worker in WORKERS','assert worker in '+repr(WORKERS)+' and not sys.flags.optimize')
        program=checked_program(program, WORKERS)
    if tuple(units)==FOUR_UNIT_BATCH:
        from historical_worker_placement import POOL_WORKERS
        from start_revised_structure_causal import replace_once
        program=replace_once(program,f'WORKERS = {WORKERS!r}',f'WORKERS = {(WORKERS+POOL_WORKERS+L40S_WORKERS)!r}')
        program=replace_once(program,'    assert worker in WORKERS', """    assert worker in WORKERS
    import time
    host, ids = worker.rsplit(':gpu',1)
    cards = set(ids.split(','))
    for attempt in range(6):
        response = Session().send_request('workers','get_all',json={})
        response.raise_for_status()
        peers = response.json()['data']['workers']
        assert any(w['id']==worker for w in peers)
        overlaps = []
        for peer in peers:
            wid = peer['id']
            running = (peer.get('task') or {}).get('id')
            if not running or running==task.id or not wid.startswith(host+':'):
                continue
            if ':gpu' not in wid or cards.intersection(wid.rsplit(':gpu',1)[1].split(',')):
                overlaps.append(wid)
        if not overlaps:
            break
        time.sleep(5)
    else:
        raise RuntimeError('Worker overlaps active allocations: '+repr(overlaps))""")
        first=program.index('        raw = subprocess.check_output')
        end=program.index("        assert result['events']",first)
        program=program[:first]+"""        output = work/'checked-charges.json'
        subprocess.run([sys.executable,'-Bu',str(root/'parallel_activation_charges.py'),
            '--manifest',str(manifest),'--manifest-sha256',FILES[manifest.name][0],
            '--database',str(db),'--output',str(output)],check=True)
        result=json.loads(output.read_bytes())
        ranks=result['rank_processes']
        assert len(ranks)==16 and {r['rank'] for r in ranks}==set(range(16))
        assert len({r['pid'] for r in ranks})==16 and all(r['activations']>0 for r in ranks)
"""+program[end:]
    compile(program,ENTRY,'exec')
    return program


def collect(client, task, units=UNITS):
    inputs = ROOT/'resumed-activation-inputs'
    width = 16
    quartet_workers = None
    compact_control = None
    is_trio = task['script']['entry_point'] == 'compact_charge_trio.py'
    is_direct_trio = task['script']['entry_point'] == 'direct_charge_trio.py'
    if is_trio:
        from prepare_compact_charge_trio import WORKERS as quartet_workers, verify_controls
        if any(a['key'] == 'trio-charge-control' for a in task['execution'].get('artifacts', [])):
            width, compact_control = verify_controls(client, task, units, inputs)
    elif is_direct_trio:
        from prepare_direct_charge_trio import WORKERS as quartet_workers, verify_admission
        if any(a['key'] == 'trio-direct-admission' for a in task['execution'].get('artifacts', [])):
            width, compact_control = verify_admission(client, task, units, inputs)
    if tuple(units) == FOUR_UNIT_BATCH:
        if task['script']['entry_point'] == 'charge_quartet_eight.py':
            from prepare_charge_quartet import WIDTH, WORKERS as quartet_workers, build
            assert task['script']['diff'] == build()
            width = WIDTH
        elif task['script']['entry_point'] == 'compact_charge_quartet.py':
            from prepare_compact_charge_quartet import WORKERS as quartet_workers, verify
            from collect_revised_coverage import document
            verify(client,task)
            if any(a['key']=='quartet-charge-control' for a in task['execution'].get('artifacts',[])):
                profile,raw = document(client,task,'quartet-charge-control')
                assert profile['task']==task['id'] and profile['worker']==task['last_worker'] in quartet_workers
                assert profile['processes_per_unit']==width and profile['full_unit_acceptance'] is False
                assert set(map(int,profile['units']))==set(units)
                for n in units:
                    sample = profile['units'][str(n)]
                    manifest = (inputs/f'unit{n}.json').read_bytes()
                    assert sample['manifest']==digest(manifest)
                    assert sample['database_sha256']==json.loads(manifest)['database_sha256']
                    assert all(sample['new'][key]==sample['old'][key] for key in ('proof','component','activations','charges'))
                    assert len(bytes.fromhex(sample['new']['proof']))==32
                    assert sample['new']['charges']>0 and sample['new']['activations']>=12
                compact_control = digest(raw),profile
                out = ROOT/'resumed-activation-readbacks'/task['id']
                out.mkdir(parents=True,exist_ok=True)
                save_once(out/'quartet-charge-control.json',raw)
    registered = {a['key']:a for a in task.get('execution',{}).get('artifacts',[])}
    received = []
    for unit in units:
        key = f'unit{unit}-activation-charges'
        if key not in registered:
            continue
        record = registered[key]
        raw = client.read_artifact(record)
        assert digest(raw) == record['hash'] and len(raw) == record['content_size']
        receipt = json.loads(raw)
        if task['script']['entry_point']=='compact_charge_quartet.py' or is_trio or is_direct_trio:
            assert compact_control and receipt['control_sha256']==compact_control[0]
            assert receipt['component_activations']==compact_control[1]['units'][str(unit)]['activations']
            assert receipt['state_charges']==sum(row['state_charges'] for row in receipt['rank_processes'])
        manifest = (inputs/f'unit{unit}.json').read_bytes()
        spec = json.loads(manifest)
        permitted=WORKERS
        if tuple(units)==(77,):
            from historical_worker_placement import POOL_WORKERS, verify_worker
            if task['last_worker'] in POOL_WORKERS:
                verify_worker(client,task,dict(tested_3090_groups=list(POOL_WORKERS)))
            permitted=WORKERS+POOL_WORKERS
        mixed=False
        if tuple(units)==(5,23,32):
            from prepare_a100_5_23_32_35 import RECORD, WORKERS as A100_WORKERS
            mixed=RECORD.exists() and task['id']==json.loads(RECORD.read_bytes())['task']
        if tuple(units)==FOUR_UNIT_BATCH or mixed or is_trio or is_direct_trio:
            from historical_worker_placement import POOL_WORKERS
            permitted=A100_WORKERS if mixed else WORKERS+POOL_WORKERS+L40S_WORKERS
            ranks=receipt['rank_processes']
            if quartet_workers:
                permitted = quartet_workers
            assert len(ranks)==width and {r['rank'] for r in ranks}==set(range(width))
            assert len({r['pid'] for r in ranks})==width and all(r['activations']>0 for r in ranks)
            assert sum(r['activations'] for r in ranks)==receipt['component_activations']
            assert sum(r['retained'] for r in ranks)==receipt['retained_states']
        assert receipt['task'] == task['id'] and receipt['worker'] == task['last_worker'] in permitted
        assert receipt['unit'] == unit and receipt['manifest_sha256'] == digest(manifest)
        assert receipt['archive'] == spec['archive'] and receipt['database_sha256'] == spec['database_sha256']
        assert receipt['events'] == spec['case']['events'] and receipt['full_unit_acceptance'] is False
        assert all(type(receipt[k]) is int and receipt[k] > 0
                   for k in ('component_activations','retained_states','state_charges'))
        out = ROOT/'resumed-activation-readbacks'/task['id']
        out.mkdir(parents=True,exist_ok=True)
        save_once(out/(key+'.json'),raw)
        received.append(unit)
    if task['status'] == 'completed' and set(received) != set(units):
        raise ValueError('Completed charge replay is missing registered unit results')
    return received


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    parser.add_argument('--units',choices=['50,59,68','5,23,32','14,41','53,77','35,62,80','77','14,41,50,59'],default='50,59,68')
    args = parser.parse_args()
    units = tuple(map(int,args.units.split(',')))
    if units == FOUR_UNIT_BATCH:
        from prepare_compact_charge_quartet import main as prepare_quartet
        return prepare_quartet(args.dispatch)
    program = source(units)
    sha = digest(program.encode())
    client = ClearML()
    parent = client.get_task(PARENT)
    assert parent['container']['image'] == IMAGE and digest(parent['script']['diff'].encode()) == PARENT_SHA
    task = register_derived_task(client,parent,'V2V resumed activation charges '+' '.join(map(str,units))+' '+sha[:12],ENTRY,program)
    save_once(ROOT/f'resumed-activation-task-{sha[:12]}.json',encoded(dict(task=task['id'],source_sha256=sha,
              parent=PARENT,units=units,image=IMAGE)))
    print(task['id'],task['status'],flush=True)
    if task['status'] != 'created':
        print('verified receipts',collect(client,task,units))
    if args.dispatch and task['status'] == 'created':
        pools={'GPU4-3090':'10.100.34.27-3090',**POOLS} if units==(77,) else POOLS
        print('assigned queue',enqueue_on_idle_four(client,task['id'],pool_hosts=pools))


if __name__ == '__main__':
    main()
