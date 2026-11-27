"""Run four charge audits concurrently with eight component processes each."""
import argparse
import ast
import base64
import gzip
import json

from prepare_a100_5_23_32_35 import assignment, logged_charge_engine
from prepare_a100_four_unit_batch import WORKERS
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_resumed_activation_task import FOUR_UNIT_BATCH, source
from start_revised_structure_causal import replace_once

OLD = ROOT/'resumed-activation-task-bb5f2dee8f05.json'
ENTRY = 'charge_quartet_eight.py'
WIDTH = 8
# Both frozen selectors traverse latest roots independently using the same four scalar filters.
FORESTS = {'37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe',
           'efabe46264112c242c54f582f8c8dfc9a51911686a224b92ccd7b097c093f6da'}


def build():
    src = source(FOUR_UNIT_BATCH)
    old = json.loads(OLD.read_bytes())
    assert digest(src.encode()) == old['source_sha256']
    files = ast.literal_eval(ast.parse(assignment(src, 'FILES')).body[0].value)
    forests = set()
    for n in FOUR_UNIT_BATCH:
        manifest = json.loads(gzip.decompress(base64.b64decode(files[f'unit{n}.json'][1])))
        forests.update(row['forest_sha256'] for row in manifest['intervals'])
    assert forests == FORESTS
    engine = replace_once(logged_charge_engine(), 'WORKERS = 16', f'WORKERS = {WIDTH}')
    engine = replace_once(engine, 'from charge_rank_steps import CachedComponent, RankSteps',
                          'from charge_rank_steps import RankSteps\n    from charge_branch_cache import ReusedBranches')
    engine = replace_once(engine, ' = CachedComponent(db,', ' = ReusedBranches(db,')
    for name, body in [('parallel_activation_charges.py', engine),
                       ('charge_rank_steps.py', (ROOT/'charge_rank_steps.py').read_text()),
                       ('charge_branch_cache.py', (ROOT/'charge_branch_cache.py').read_text())]:
        compile(body, name, 'exec')
        raw = body.encode()
        files[name] = digest(raw), base64.b64encode(gzip.compress(raw, mtime=0)).decode()
    src = replace_once(src, assignment(src, 'FILES'), f'FILES = {files!r}')
    src = replace_once(src, assignment(src, 'WORKERS'), f'WORKERS = {WORKERS!r}')
    src = replace_once(src, 'assert len(ranks)==16 and {r[\'rank\'] for r in ranks}==set(range(16))',
                       "assert len(ranks)==8 and {r['rank'] for r in ranks}==set(range(8))")
    src = replace_once(src, "len({r['pid'] for r in ranks})==16", "len({r['pid'] for r in ranks})==8")
    src = replace_once(src, '    assert worker in WORKERS', '''    assert worker in WORKERS and UNITS==(14,41,50,59)
    print('V2V_CHARGE_QUARTET',worker,UNITS,'8 processes per unit',flush=True)''')
    compile(src, ENTRY, 'exec')
    return src


def main(dispatch):
    c = ClearML()
    old = json.loads(OLD.read_bytes())
    parent = c.get_task(old['task'])
    assert digest(parent['script']['diff'].encode()) == old['source_sha256']
    assert parent['status'] == 'stopped' and not any(a['key'].endswith('-activation-charges')
                                                    for a in parent['execution'].get('artifacts', []))
    program = build()
    sha = digest(program.encode())
    job = register_derived_task(c, parent, 'V2V A100 charge 14 41 50 59 eight processes each '+sha[:12], ENTRY, program)
    reg = dict(task=job['id'], source_sha256=sha, parent=parent['id'], units=list(FOUR_UNIT_BATCH),
               processes_per_unit=WIDTH, workers=list(WORKERS), image=parent['container']['image'])
    save_once(ROOT/f'resumed-activation-task-{sha[:12]}.json', encoded(reg))
    print(job['id'], job['status'], flush=True)
    if job['status'] in ('in_progress','completed') and job['execution'].get('artifacts'):
        from prepare_resumed_activation_task import collect
        print('verified receipts', collect(c, job, FOUR_UNIT_BATCH), flush=True)
    if dispatch and job['status']=='created':
        print('queue', enqueue_on_idle_four(c, job['id'], pool_hosts={'GPU4-A100':'10.100.34.18-A100'}), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dispatch', action='store_true')
    main(ap.parse_args().dispatch)
