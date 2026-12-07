"""Replace the stalled sample comparisons with direct charge admission."""
import argparse
import ast
import base64
import fcntl
import gzip
import json

from prepare_compact_charge_trio import (
    DIRECTORY, ENTRY as PREVIOUS_ENTRY, FIXED_COMPANION, FIXED_TRIO_SHA,
    HOST, QUEUE, ROOT, UNITS, WORKERS, ClearML, companion_control, constant,
    digest, encoded, read, receipt, save_once, verify,
)
from prepare_a100_5_23_32_35 import assignment
from prepare_control_census import enqueue_on_idle_four, register_derived_task
from start_revised_structure_causal import replace_once
from v2v_worker_batch import require_batch

ENTRY = 'direct_charge_trio.py'
PREVIOUS = ROOT / f'resumed-activation-task-{FIXED_TRIO_SHA[:12]}.json'


def donor(client):
    control = companion_control(client, FIXED_COMPANION)
    task = read(client, control['task'])
    assert task['status'] == 'completed'
    source = task['script']['diff']
    files = constant(source, 'FILES')
    proofs = {}
    peak = 0
    for unit in constant(source, 'UNITS'):
        report, pin = receipt(client, task, f'unit{unit}-activation-charges')
        assert report['task'] == task['id'] and report['unit'] == unit
        assert report['control_sha256'] == control['sha256']
        ranks = report['rank_processes']
        assert len(ranks) == len({r['pid'] for r in ranks}) == 16
        assert {r['rank'] for r in ranks} == set(range(16))
        for key, total in (('activations', 'component_activations'), ('retained', 'retained_states'),
                           ('state_charges', 'state_charges')):
            assert sum(r[key] for r in ranks) == report[total]
        assert all(type(r['VmPeak']) is int and r['VmPeak'] > 0 for r in ranks)
        peak = max(peak, *(r['VmPeak'] for r in ranks))
        proofs[unit] = pin
    return task, files, dict(control, results=proofs, peak=peak)


def reuse_unit35(task, root):
    old = Task.get_task(task_id=PRIOR_TASK)
    assert str(old.status) == 'stopped'
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        path = Path(temporary) / 'unit35-readback.json'
        checked_download(old, UNIT35_RECEIPT['key'], UNIT35_RECEIPT, path)
        prior = json.loads(path.read_bytes())
    assert prior['prior_task'] == UNIT35_SOURCE_TASK
    assert prior['artifacts'] == list(UNIT35) and prior['all_sha256_verified'] is True
    assert prior['reused_for_recompute'] is False
    return publish(task, root, 'unit35-prior-artifact-readback', prior)


def unpack(pin, packed):
    raw = gzip.decompress(base64.b64decode(packed, validate=True))
    assert digest(raw) == pin
    return raw


def patch_function(source, name, replacement):
    node, = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name == name]
    return replace_once(source, ast.get_source_segment(source, node), replacement)


def build(client, old, approval):
    verify(client, old, approval)
    assert old['status'] == 'stopped' and old['script']['entry_point'] == PREVIOUS_ENTRY
    assert [a['key'] for a in old['execution']['artifacts']] == ['unit35-prior-artifact-readback']
    source = old['script']['diff']
    prior, pin = receipt(client, old, 'unit35-prior-artifact-readback')
    assert prior['prior_task'] == constant(source, 'PRIOR_TASK')
    assert prior['artifacts'] == list(constant(source, 'UNIT35')) and prior['all_sha256_verified'] is True
    donor_task, checked, qualification = donor(client)
    assert donor_task['container']['image'] == old['container']['image']
    files = constant(source, 'FILES')
    for name in ('replay_activation_charges.py', 'scan_ci_state_charges.py', 'charge_rank_steps.py',
                 'quartet_resources.py'):
        assert checked[name] == files[name]
    for unit in UNITS:
        spec = json.loads(unpack(*files[f'unit{unit}.json']))
        for interval in spec['intervals']:
            assert checked[interval['forest_path']] == files[interval['forest_path']]
    files['compact_charge_history.py'] = checked['compact_charge_history.py']
    engine = unpack(*checked['compact_charge_engine.py']).decode()
    engine = replace_once(engine, 'WIDTH = 16',
                          "WIDTH = int(os.environ['RBF_CHARGE_PROCESSES'])\nassert 8 <= WIDTH <= 32")
    lo, hi = engine.index('    eligible = sorted('), engine.index('    return dict(groups=groups')
    engine = engine[:lo] + '    sample = None  # Direct admission does not run a sample comparison.\n' + engine[hi:]
    compile(engine, 'compact_charge_engine.py', 'exec')
    raw = engine.encode()
    files['compact_charge_engine.py'] = digest(raw), base64.b64encode(gzip.compress(raw, mtime=0)).decode()
    source = replace_once(source, assignment(source, 'FILES'), f'FILES = {files!r}')
    source = replace_once(source, assignment(source, 'PRIOR_TASK'), f"PRIOR_TASK = {old['id']!r}")
    constants = dict(UNIT35_SOURCE_TASK=prior['prior_task'], QUALIFICATION=qualification,
                     UNIT35_RECEIPT=dict(key='unit35-prior-artifact-readback', bytes=504, sha256=pin))
    source = '\n'.join(f'{k} = {v!r}' for k, v in constants.items()) + '\n' + source
    import inspect
    source = patch_function(source, 'preserve_unit35', inspect.getsource(reuse_unit35))
    source = replace_once(source, 'prior_sha = preserve_unit35(task, root)', 'prior_sha = reuse_unit35(task, root)')
    source = replace_once(source, "MALLOC_ARENA_MAX='2')", "MALLOC_ARENA_MAX='2', SQLITE_TMPDIR=str(root))")
    block = """    plan = engine('prepare',unit,root)
    return dict(activations=plan['activations'], manifest=FILES[f'unit{unit}.json'][0],
                database_sha256=spec['database_sha256'])

"""
    start, finish = source.index("    plan = engine('prepare',unit,root)"), source.index('def publish(')
    source = source[:start] + block + source[finish:]
    source = replace_once(source, "    admission = allocation(*resources(), cpu_headroom(), len(UNITS), 1024**3)",
                          """    floor = max(1024**3, QUALIFICATION['peak'] * 5 // 4 + 64 * 1024**2)
    admission = allocation(*resources(), cpu_headroom(), len(UNITS), floor)""")
    source = replace_once(source, """        peak = max(doc['new']['VmPeak'] for doc in controls.values())
        required_per_rank = peak * 5 // 4 + 64 * 1024**2
""", '')
    source = replace_once(source, 'rank_bytes < required_per_rank', 'rank_bytes < floor')
    source = replace_once(source, '{required_per_rank=}', '{floor=}')
    source = replace_once(source, 'admission.update(rank_bytes=rank_bytes, profiled_peak_bytes=peak)',
                          "admission.update(rank_bytes=rank_bytes, qualification_peak_bytes=QUALIFICATION['peak'])")
    source = replace_once(source, "'trio-charge-control'", "'trio-direct-admission'")
    source = replace_once(source, 'processes_per_unit=width, unit35_readback_sha256=prior_sha,',
                          'processes_per_unit=width, unit35_readback_sha256=prior_sha,\n'
                          '                             qualification=QUALIFICATION, per_unit_comparison=False,')
    compile(source, ENTRY, 'exec')
    require_batch(dict(name='V2V direct charge 5 23 32', script=dict(diff=source)))
    return source


def verify_program(job, reg):
    previous = json.loads(PREVIOUS.read_bytes())
    assert job['id'] == reg['task'] and job['parent'] == reg['parent'] == previous['task']
    assert reg['units'] == list(UNITS) and reg['workers'] == list(WORKERS)
    assert job['script']['entry_point'] == ENTRY and job['container']['image'] == reg['image']
    raw = job['script']['diff'].encode()
    pin = reg['source_sha256']
    assert digest(raw) == pin and raw == (DIRECTORY / f'direct-trio-{pin}.py').read_bytes()


def verify_admission(client, job, units, inputs):
    assert tuple(units) == UNITS
    source = job['script']['diff']
    pin = digest(source.encode())
    reg = json.loads((ROOT / f'resumed-activation-task-{pin[:12]}.json').read_bytes())
    verify_program(job, reg)
    admission, pin = receipt(client, job, 'trio-direct-admission')
    old, old_pin = receipt(client, job, 'unit35-prior-artifact-readback')
    assert admission['task'] == job['id'] and admission['worker'] == job['last_worker'] in WORKERS
    assert admission['full_unit_acceptance'] is False and admission['per_unit_comparison'] is False
    assert admission['qualification'] == json.loads(json.dumps(constant(source, 'QUALIFICATION')))
    assert old_pin == admission['unit35_readback_sha256'] and old['all_sha256_verified'] is True
    assert old['prior_task'] == constant(source, 'UNIT35_SOURCE_TASK') and old['reused_for_recompute'] is False
    assert old['artifacts'] == list(constant(source, 'UNIT35'))
    width = admission['processes_per_unit']
    assert type(width) is int and 8 <= width <= 32 and admission['admission']['processes_per_unit'] == width
    assert set(map(int, admission['units'])) == set(UNITS)
    for unit in UNITS:
        row = admission['units'][str(unit)]
        manifest = (inputs / f'unit{unit}.json').read_bytes()
        assert row['manifest'] == digest(manifest) and row['database_sha256'] == json.loads(manifest)['database_sha256']
        assert type(row['activations']) is int and row['activations'] > 0
    return width, (pin, admission)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-sha')
    opts = parser.parse_args()
    client = ClearML()
    approved = json.loads(PREVIOUS.read_bytes())
    old = read(client, approved['task'])
    source = build(client, old, approved)
    pin = digest(source.encode())
    save_once(DIRECTORY / f'direct-trio-{pin}.py', source.encode())
    print(json.dumps(dict(source_bytes=len(source.encode()), source_sha256=pin, old=old['id'],
                          units=UNITS, qualification=constant(source, 'QUALIFICATION'))), flush=True)
    if opts.approved_sha is None:
        return
    assert opts.approved_sha == pin
    name = 'V2V direct charge 5 23 32 ' + pin[:14]
    with (ROOT / 'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        job = register_derived_task(client, old, name, ENTRY, source)
        reg = dict(task=job['id'], parent=old['id'], units=list(UNITS), workers=list(WORKERS),
                   direct_charge_trio=True, source_sha256=pin, image=old['container']['image'])
        verify_program(job, reg)
        save_once(ROOT / f'resumed-activation-task-{pin[:12]}.json', encoded(reg))
    queue = enqueue_on_idle_four(client, job['id'], pool_hosts={QUEUE: HOST}) if job['status'] == 'created' else None
    print(job['id'], read(client, job['id'])['status'], queue, flush=True)


if __name__ == '__main__':
    main()
