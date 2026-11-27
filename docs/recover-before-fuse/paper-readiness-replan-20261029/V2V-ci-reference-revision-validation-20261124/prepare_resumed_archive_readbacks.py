"""Verify the final 35, 62 and 80 archives against their original event partitions."""
import argparse
import ast
import base64
import gzip
import json
from pathlib import Path

from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_direct_ci_batches import POOLS, WORKERS
from prepare_historical_ci_followup import RESUMED_SHA, json_receipt
from verify_original_input_bindings import INPUTS, INVENTORY, INVENTORY_SHA, source_file

PARENT = '67175ab3dbe149a59d77606a8b710e8e'
PARENT_SHA = 'e48b4b0bc319aaa0ed2d5bf96a552efa5ba4caab002db8fecc2f18461ce7aa2d'
UNITS = (35, 62, 80)


def registration_path(stage):
    assert stage in ('final-archive-readback', 'raw-factors', 'semantic')
    return ROOT/f'resumed-{stage}-unit-keyed-task.json'


def build(parent):
    reader = parent['script']['diff']
    assert parent['status'] == 'completed' and digest(reader.encode()) == PARENT_SHA
    inventory = INVENTORY.read_bytes()
    routes = (ROOT/'historical-resumed-ci-routes.json').read_bytes()
    assert digest(inventory) == INVENTORY_SHA and digest(routes) == RESUMED_SHA
    cases = {}
    for row in json.loads(routes)['units']:
        n = row['unit']
        if n not in UNITS:
            continue
        spec = json.loads(inventory)['units'][n]
        plan = json.loads((INPUTS/f"seed{spec['seed']}-deployment-plan.json").read_bytes())
        schedule = source_file(plan['cases'][spec['case_index']]['original_bindings']['schedule'])
        assert digest(schedule) == spec['full_schedule_sha256']
        lines = schedule.splitlines(keepends=True)
        partition = b''.join(lines[i] for i in spec['event_indices'])
        assert digest(partition) == spec['partition_original_bytes_sha256']
        job = json.loads((ROOT/f'resumed-activation-inputs/unit{n}.json').read_bytes())
        r = row['resume']
        assert job['historical_route_sha256'] == RESUMED_SHA and job['archive'] == r['archive']
        assert {k:job['database'][k] for k in ('bytes','sha256')} == r['historical_database']
        assert r['terminal']['events'] == spec['events'] and r['terminal']['factor_rows'] == spec['expected_original_factor_rows']
        cases[n] = dict(unit=n,archive=r['archive'],database=job['database'],log=r['log'],terminal=r['terminal'],
                        source=r['source_sha256'],partition_sha256=digest(partition),
                        partition=base64.b64encode(gzip.compress(partition,mtime=0)).decode())
    assert set(cases) == set(UNITS)
    defs = {n.name:ast.get_source_segment(reader,n) for n in ast.parse(reader).body
            if isinstance(n,ast.FunctionDef) and n.name in ('sha','download_registered','read_one')}
    original = defs['read_one']
    unpack = original[original.index("    with tarfile.open(tarpath,"):original.index("    u=pin['spec']")]
    sql = original[original.index('    with closing(sqlite3.connect'):original.index('    result=dict')]
    sql = sql.replace("u['expected_original_factor_rows']", "pin['terminal']['factor_rows']")
    program = """import base64, gzip, hashlib, json, os, requests, shutil, sqlite3, tarfile, tempfile
from pathlib import Path, PurePosixPath
from contextlib import closing
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from clearml import Task
from clearml.backend_api.session import Session
"""
    program += defs['sha']+'\n'+defs['download_registered']+'\n'
    program += f'CASES={cases!r}\nWORKERS={WORKERS!r}\n'
    program += """def read_archive(task, root, unit_id, upload_lock):
    pin=CASES[unit_id]
    assert pin['unit']==unit_id
    slot=root/str(unit_id)
    slot.mkdir()
    parent=Task.get_task(task_id=pin['archive']['task'])
    assert str(parent.status)=='completed' and hashlib.sha256(parent.data.script.diff.encode()).hexdigest()==pin['source']
    log=slot/'producer.log'
    download_registered(pin['log'],log)
    assert json.loads(log.read_bytes().splitlines()[-1])==pin['terminal']
    tarpath=slot/'registered.tar.gz'
    download_registered(pin['archive'],tarpath)
    members={}
""" + unpack + """    assert members[dbfile.name]==pin['database']
    partition=gzip.decompress(base64.b64decode(pin['partition'],validate=True))
    assert hashlib.sha256(partition).hexdigest()==pin['partition_sha256']
    expected=[json.loads(line)['event_id'] for line in partition.splitlines()]
    assert len(expected)==len(set(expected))==pin['terminal']['events']
""" + sql + """    report=dict(unit=unit_id, task=task.id, producer=parent.id, archive=pin['archive'], database=members[dbfile.name],
                registered_members=members, events=len(expected), factor_rows=pin['terminal']['factor_rows'],
                partition_sha256=pin['partition_sha256'], all_event_ids_and_serialized_outputs_verified=True,
                whole_unit_independent_six_checks_passed=False)
    path=slot/'readback.json'
    path.write_text(json.dumps(report,sort_keys=True))
    with upload_lock:
        assert task.upload_artifact(f'unit{unit_id}-independent-archive-readback',path,wait_on_upload=True)
    print('Verified final archive',unit_id,flush=True)
    return unit_id

if __name__=='__main__':
    assert __debug__
    task=Task.init()
    assert Task.get_task(task_id=task.id).data.last_worker in WORKERS
    with tempfile.TemporaryDirectory(dir='/clearml_agent_cache') as tmp:
        root=Path(tmp)
        assert shutil.disk_usage(root).free>sum(p['archive']['bytes']+p['database']['bytes'] for p in CASES.values())+15*1024**3
        with ThreadPoolExecutor(len(CASES)) as pool:
            upload_lock=Lock()
            jobs=[pool.submit(read_archive,task,root,n,upload_lock) for n in CASES]
            assert {job.result() for job in jobs}==set(CASES)
        task.flush(wait_for_uploads=True)
        uploaded=Task.get_task(task_id=task.id)
        uploaded.reload()
        assert {f'unit{n}-independent-archive-readback' for n in CASES} <= set(uploaded.artifacts)
"""
    compile(program,'resumed_archive_readback.py','exec')
    return program, cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    args = parser.parse_args()
    client = ClearML()
    parent = client.get_task(PARENT)
    program, cases = build(parent)
    pin = digest(program.encode())
    for case in cases.values():
        producer = client.get_task(case['archive']['task'])
        assert producer['status'] == 'completed' and digest(producer['script']['diff'].encode()) == case['source']
        log, _ = json_receipt(client,producer,case['log']['key'])
        assert digest(log)==case['log']['sha256'] and json.loads(log.splitlines()[-1])==case['terminal']
    task = register_derived_task(client,parent,'V2V resumed final archive readback 35 62 80 '+pin[:12],
                                'resumed_archive_readback.py',program)
    save_once(registration_path('final-archive-readback'),encoded(dict(task=task['id'],source_sha256=pin,units=UNITS)))
    print(task['id'],task['status'])
    keys = {a['key'] for a in task['execution'].get('artifacts',[])}
    verified = []
    for n, case in cases.items():
        key = f'unit{n}-independent-archive-readback'
        if key not in keys:
            continue
        raw, _ = json_receipt(client,task,key)
        result = json.loads(raw)
        assert result['unit']==n and result['task']==task['id'] and task['last_worker'] in WORKERS
        assert result['producer']==case['archive']['task'] and result['archive']==case['archive']
        assert result['database']==case['database'] and result['partition_sha256']==case['partition_sha256']
        assert result['events']==case['terminal']['events'] and result['factor_rows']==case['terminal']['factor_rows']
        assert result['registered_members'][Path(case['database']['member']).name]==case['database']
        assert result['all_event_ids_and_serialized_outputs_verified'] is True
        assert result['whole_unit_independent_six_checks_passed'] is False
        out = ROOT/'resumed-final-archive-readbacks'
        out.mkdir(exist_ok=True)
        save_once(out/f'unit{n}.json', raw)
        verified.append(n)
    if task['status']=='completed':
        assert set(verified)==set(UNITS)
    print('verified final archives',verified)
    if args.dispatch and task['status']=='created':
        print('queue',enqueue_on_idle_four(client,task['id'],pool_hosts=POOLS))
