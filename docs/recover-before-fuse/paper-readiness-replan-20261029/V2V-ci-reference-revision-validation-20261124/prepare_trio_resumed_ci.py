"""Run the remaining numerical CI for units 5, 23 and 32 on an eligible worker."""
import argparse
import base64
import inspect
import json

from prepare_a100_5_23_32_35 import assignment
from prepare_compact_charge_trio import ROOT, ClearML, constant, digest, encoded, read, save_once
from prepare_control_census import enqueue_on_idle_four, register_derived_task
from prepare_direct_charge_trio import verify_program, patch_function
from prepare_resumed_activation_task import collect
from review_unit73_roundoff import FIRST
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

UNITS = (5, 23, 32)
ENTRY = 'trio_resumed_numerical.py'
REFERENCE = ROOT / 'quartet-resumed-numerical-14-41-50-59-a100.json'
CHARGE = ROOT / 'resumed-activation-task-0456f2c7dac3.json'
POOLS = {'GPU4-A100': '10.100.34.18-A100', 'GPU4-2080ti': 'ubuntu26-2',
         'GPU4-3090': '10.100.34.27-3090'}
WORKERS = tuple(host+':gpu'+cards for host in POOLS.values() for cards in ('0,1,2,3', '4,5,6,7'))
RECORD = ROOT / 'a100-pending-quartets-20261127' / 'numerical-trio.json'


def choose_width():
    from quartet_resources import resources
    cpu, available = resources()
    headroom = cpu_headroom()
    units = len(PARALLEL_UNITS)
    budget = min(available * 3 // 4, available - 4 * 1024**3)
    width = min(25, (int(min(cpu, headroom)) - units) // units,
                budget // units // (768 * 1024**2) - 4)
    if width < 4:
        raise ValueError(f'Insufficient CPU or memory for three concurrent CI replays: {cpu=} {headroom=} {available=}')
    return dict(width=width, cpu=cpu, idle_cpus=headroom, available=available, budget=budget)


def balance_ci(catalog, charges, width):
    groups = [[] for _ in range(width)]
    load = [0] * width
    for component in sorted(catalog, key=lambda n: (-charges[n], n)):
        lane = min(range(width), key=lambda i: (load[i], len(groups[i]), i))
        groups[lane].append(component)
        load[lane] += max(1, charges[component])
    assert all(groups)
    return groups


def bounded_links(db, n):
    @lru_cache(maxsize=16384)
    def links(handle):
        row, = db.execute(f'SELECT previous_root,depth,root FROM pc{n}_prefixes WHERE h=?', (handle,)).fetchall()
        return row
    return links


def build(client):
    charge_reg = json.loads(CHARGE.read_bytes())
    charge = read(client, charge_reg['task'])
    verify_program(charge, charge_reg)
    assert charge['status'] == 'completed' and collect(client, charge, UNITS) == list(UNITS)
    refs = {}
    for unit in UNITS:
        key = f'unit{unit}-activation-charges'
        artifact, = [a for a in charge['execution']['artifacts'] if a['key'] == key]
        manifest = (ROOT / 'resumed-activation-inputs' / f'unit{unit}.json').read_text()
        refs[str(unit)] = dict(manifest=manifest, manifest_sha256=digest(manifest.encode()),
                               charge=dict(task=charge['id'], key=key, bytes=artifact['content_size'], sha256=artifact['hash']))
    ref = json.loads(REFERENCE.read_bytes())
    template = read(client, ref['task'])
    assert template['status'] == 'completed' and template['script']['entry_point'] == 'quartet_resumed_numerical.py'
    source = template['script']['diff']
    assert digest(source.encode()) == ref['source_sha256']
    for name, value in (('POOLS', WORKERS), ('PARALLEL_UNITS', UNITS), ('REVIEWS', refs)):
        source = replace_once(source, assignment(source, name), f'{name} = {value!r}')

    old_files = constant(source, 'RANK_FILES')
    def bytes_for(name):
        pin, blob = old_files[name]
        raw = base64.b64decode(blob, validate=True)
        assert digest(raw) == pin
        return raw.decode()

    engine = bytes_for('quartet_resumed_ci.py')
    engine = replace_once(engine, 'WIDTH=16', "WIDTH=int(os.environ['RBF_NUMERICAL_WIDTH'])")
    engine = replace_once(engine, 'def run_parallel(db,case):', inspect.getsource(balance_ci)+'\n\ndef run_parallel(db,case):')
    engine = replace_once(engine, 'assert len(groups)==WIDTH and all(groups) and sorted(n for g in groups for n in g)==catalog',
                          'assert len(groups)==25 and all(groups) and sorted(n for g in groups for n in g)==catalog\n'
                          '    if len(groups)!=WIDTH:\n        groups=balance_ci(catalog,charges,WIDTH)')
    engine = replace_once(engine, 'def replay_component(db,', inspect.getsource(bounded_links)+'\n\ndef replay_component(db,')
    engine = replace_once(engine, "links={h:(p,d,r) for h,p,d,r in db.execute(f'SELECT h,previous_root,depth,root FROM pc{n}_prefixes')}",
                          'links=bounded_links(db,n)')
    engine = replace_once(engine, 'parent,depth,root=links[cursor]', 'parent,depth,root=links(cursor)')
    engine = replace_once(engine, 'links[parent][1]<depth and links[parent][2]==root',
                          'links(parent)[1]<depth and links(parent)[2]==root')
    engine = replace_once(engine, 'components=len(records))', "components=len(records),component_ids=[r['component'] for r,_ in records])")
    pool = replace_once(bytes_for('pool_aggregation.py'), 'WORKERS=16',
                        "import os\nWORKERS=int(os.environ['RBF_NUMERICAL_WIDTH'])")
    files = dict(old_files)
    for name, text in (('quartet_resumed_ci.py', engine), ('pool_aggregation.py', pool),
                       ('quartet_resources.py', (ROOT/'quartet_resources.py').read_text())):
        raw = text.encode()
        compile(raw, name, 'exec')
        files[name] = digest(raw), base64.b64encode(raw).decode()
    source = replace_once(source, assignment(source, 'RANK_FILES'), f'RANK_FILES = {files!r}')
    helpers = (ROOT/'compact_charge_trio_worker.py').read_text()
    import ast
    cpu = next(ast.get_source_segment(helpers, n) for n in ast.parse(helpers).body if getattr(n, 'name', None)=='cpu_headroom')
    source = replace_once(source, 'def run_resumed():', cpu+'\n\n'+inspect.getsource(choose_width)+'\n\ndef run_resumed():')
    source = replace_once(source, 'assert tuple(units)==PARALLEL_UNITS and len(os.sched_getaffinity(0))>=64',
                          'assert tuple(units)==PARALLEL_UNITS')
    source = replace_once(source, '        specs=[json.loads',
                          """        sys.path.insert(0,str(root))
        os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                          SQLITE_TMPDIR=str(root))
        plan=choose_width()
        os.environ['RBF_NUMERICAL_WIDTH']=str(plan['width'])
        print('TRIO_CI_RESOURCES',worker,plan,flush=True)
        specs=[json.loads""")
    source = replace_once(source, 'sample_sha256=sample_sha,units=units)',
                          'sample_sha256=sample_sha,units=units,resource_plan=plan)')
    compile(source, ENTRY, 'exec')
    require_batch(dict(name='V2V numerical CI 5 23 32', script=dict(diff=source)))
    return source


def registration(job, source):
    return dict(task=job['id'], charge_task=json.loads(CHARGE.read_bytes())['task'],
                source_sha256=digest(source.encode()), units=list(UNITS), optimized_trio_ci=True,
                formal_acceptance=False)


def verify(client, job, reg):
    assert reg['optimized_trio_ci'] is True and job['parent'] == FIRST
    assert job['script']['entry_point'] == ENTRY and constant(job['script']['diff'], 'PARALLEL_UNITS') == UNITS
    pin = reg['source_sha256']
    saved = RECORD.parent / f'trio-ci-{pin}.py'
    body = job['script']['diff'].encode()
    assert digest(body) == pin and body == saved.read_bytes()
    assert reg == registration(job, body.decode())
    assert not job.get('last_worker') or job['last_worker'] in WORKERS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--approved-sha')
    args = p.parse_args()
    client = ClearML()
    source = build(client)
    pin = digest(source.encode())
    save_once(RECORD.parent / f'trio-ci-{pin}.py', source.encode())
    print(json.dumps(dict(bytes=len(source.encode()), sha256=pin, units=UNITS,
                          charge_task=json.loads(CHARGE.read_bytes())['task'], queues=list(POOLS))), flush=True)
    if args.approved_sha is None:
        return
    assert args.approved_sha == pin
    parent = read(client, FIRST)
    job = register_derived_task(client, parent, 'V2V numerical CI 5 23 32 '+pin[:14], ENTRY, source)
    reg = registration(job, source)
    verify(client, job, reg)
    save_once(RECORD, encoded(reg))
    save_once(ROOT / f"resumed-ci-successor-{reg['charge_task']}-{pin[:12]}.json", encoded(reg))
    queue = enqueue_on_idle_four(client, job['id'], pool_hosts=POOLS) if job['status']=='created' else None
    print(job['id'], read(client, job['id'])['status'], queue, flush=True)


if __name__=='__main__':
    main()
