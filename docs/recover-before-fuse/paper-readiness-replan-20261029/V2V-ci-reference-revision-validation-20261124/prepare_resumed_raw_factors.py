"""Run the original raw and factor verifiers on the final 35, 62 and 80 archives."""
import argparse
import ast
import json

from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_historical_ci_followup import json_receipt
from prepare_resumed_archive_readbacks import PARENT as ARCHIVE_PARENT, UNITS, WORKERS, build, registration_path
from start_revised_raw_factors import PARENT, POOLS
from start_revised_structure_causal import replace_once
from verify_original_input_bindings import INVENTORY, INVENTORY_SHA


def program(parent, archive_task, cases):
    src = parent['script']['diff']
    assert digest(src.encode()) == '864f197be00670d37b0e73e082a660f1d204707c3bd820284dd2e70e18202ced'
    inventory = INVENTORY.read_bytes()
    assert digest(inventory) == INVENTORY_SHA
    inventory = json.loads(inventory)['units']
    specs = []
    for n, case in cases.items():
        unit = inventory[n]
        fields = ('seed','delay_us','sequence_id','events','expected_original_factor_rows','partition_original_bytes_sha256')
        spec = {k:unit[k] for k in fields}
        assert spec['partition_original_bytes_sha256']==case['partition_sha256']
        specs.append(dict(unit=n, spec=spec, producer=case['archive']['task'], archive=case['archive'], database=case['database']))
    node, = [n for n in ast.parse(src).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='SPECS']
    lines = src.splitlines(True)
    lines[node.lineno-1:node.end_lineno] = ['SPECS='+repr(specs)+'\n']
    src = ''.join(lines)
    workers = tuple(host+':'+g for host in POOLS.values() for g in ('gpu0,1,2,3','gpu4,5,6,7'))
    src = replace_once(src, "('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7')", repr(workers))
    src = replace_once(src, "'seed1337','seed2027','seed3407'", "'seed2027','seed3407'")
    src = replace_once(src, '67175ab3dbe149a59d77606a8b710e8e', archive_task['id'])
    src = replace_once(src, 'rr=read(q);assert', "rr=read(q);assert rr['database']==pin['database'] and rr['task']==previous.id and rr['unit']==num\n                assert rr['partition_sha256']==unit['partition_original_bytes_sha256'] and rr['events']==unit['events'] and rr['factor_rows']==unit['expected_original_factor_rows']\n                assert")
    src = replace_once(src, '    for pin in specs:\n', '''    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    upload_lock=Lock()
    def upload(*args,**kwargs):
        with upload_lock: return task.upload_artifact(*args,**kwargs)
    def run_one(pin):
''')
    start = src.index('    def run_one(pin):')
    end = src.index('    if errors:raise',start)
    src = src[:start]+src[start:end].replace('task.upload_artifact(', 'upload(')+'''    with ThreadPoolExecutor(len(specs)) as pool:
        list(pool.map(run_one,specs))
'''+src[end:]
    compile(src,'resumed_raw_factors.py','exec')
    return src


def semantic_program(parent, archive, cases, archive_source_sha):
    from prepare_historical_semantics import build as build_semantic
    rows = [dict(unit=n, producer=case['archive']['task'], archive=case['archive']) for n,case in cases.items()]
    src = build_semantic(parent['script']['diff'], rows[0], archive['id'], {})
    src = replace_once(src, 'SPECS='+repr(rows[:1]), 'SPECS='+repr(rows))
    src = replace_once(src, "assert str(prior.status)=='completed'", "assert str(prior.status)=='completed' and hashlib.sha256(prior.data.script.diff.encode()).hexdigest()=="+repr(archive_source_sha))
    expected = {n:dict(database=case['database'], partition_sha256=case['partition_sha256'],
                       factor_rows=case['terminal']['factor_rows'], events=case['terminal']['events'])
                for n,case in cases.items()}
    src = replace_once(src, "                p=r['database'];db=", "                assert r['task']==prior.id and all(r[k]==v for k,v in "+repr(expected)+"[n].items())\n                p=r['database'];db=")
    src = replace_once(src, '    for spec in SPECS:', """    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    upload_lock=Lock()
    def upload(*args,**kwargs):
        with upload_lock: return task.upload_artifact(*args,**kwargs)
    def run_one(spec):""")
    start = src.index('    def run_one(spec):')
    end = src.index('    if errors:raise',start)
    src = src[:start]+src[start:end].replace('task.upload_artifact(', 'upload(')+"""    with ThreadPoolExecutor(len(SPECS)) as pool:
        list(pool.map(run_one,SPECS))
"""+src[end:]
    compile(src, 'resumed_semantics.py', 'exec')
    return src


def prepare(client, semantics, dispatch):
    reg = json.loads(registration_path('final-archive-readback').read_bytes())
    archive = client.get_task(reg['task'])
    archive_source, cases = build(client.get_task(ARCHIVE_PARENT))
    assert archive['parent']==ARCHIVE_PARENT and archive['script']['diff']==archive_source
    assert digest(archive_source.encode())==reg['source_sha256'] and reg['units']==list(UNITS)
    if semantics:
        from start_revised_structure_causal import PARENT as SEMANTIC_PARENT
        parent = client.get_task(SEMANTIC_PARENT)
        src = semantic_program(parent, archive, cases, reg['source_sha256'])
        name,entry,record = 'three semantic checks','resumed_semantics.py','semantic'
    else:
        parent = client.get_task(PARENT)
        src = program(parent,archive,cases)
        name,entry,record = 'raw and factor checks','resumed_raw_factors.py','raw-factors'
    pin = digest(src.encode())
    task = register_derived_task(client,parent,'V2V resumed '+name+' 35 62 80 '+pin[:12],entry,src)
    save_once(registration_path(record),encoded(dict(task=task['id'],source_sha256=pin,
              archive_task=archive['id'],units=UNITS)))
    print(task['id'],task['status'],'archive predecessor',archive['status'])
    if archive['status']!='completed':
        if dispatch and archive['status']=='created':
            from prepare_direct_ci_batches import POOLS as archive_pools
            print('archive queue',enqueue_on_idle_four(client,archive['id'],pool_hosts=archive_pools))
        return
    assert archive['last_worker'] in WORKERS
    for n, case in cases.items():
        raw,_ = json_receipt(client,archive,f'unit{n}-independent-archive-readback')
        r = json.loads(raw)
        assert r['unit']==n and r['task']==archive['id'] and r['archive']==case['archive']
        assert r['producer']==case['archive']['task'] and r['database']==case['database']
        assert r['all_event_ids_and_serialized_outputs_verified'] is True and r['partition_sha256']==case['partition_sha256']
        assert r['events']==case['terminal']['events'] and r['factor_rows']==case['terminal']['factor_rows']
    if dispatch and task['status']=='created':
        print('queue',enqueue_on_idle_four(client,task['id'],pool_hosts=POOLS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    parser.add_argument('--semantics',action='store_true',help='Verify structure, causal consistency and conditional action search')
    args = parser.parse_args()
    prepare(ClearML(),args.semantics,args.dispatch)


if __name__=='__main__':
    main()
