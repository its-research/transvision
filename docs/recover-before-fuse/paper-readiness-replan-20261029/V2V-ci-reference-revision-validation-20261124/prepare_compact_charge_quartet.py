"""Dispatch and verify the sixteen-process replacement for the registered charge quartet."""
import argparse
import ast
import base64
import gzip
import json

from prepare_a100_5_23_32_35 import assignment
from prepare_charge_quartet import FORESTS
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from prepare_resumed_activation_task import FOUR_UNIT_BATCH
from start_revised_structure_causal import replace_once

PARENT = ROOT/'resumed-activation-task-ec27277c5804.json'
ENTRY = 'compact_charge_quartet.py'
HOST = 'ubuntu26-2'
WORKERS = tuple(HOST+':'+s for s in ('gpu0,1,2,3','gpu4,5,6,7'))
INPUTS = ('compact_charge_history.py','compact_charge_engine.py','quartet_resources.py')


def build(src):
    parent = json.loads(PARENT.read_bytes())
    assert digest(src.encode())==parent['source_sha256'] and tuple(parent['units'])==FOUR_UNIT_BATCH
    files = ast.literal_eval(ast.parse(assignment(src,'FILES')).body[0].value)
    forests = set()
    for n in FOUR_UNIT_BATCH:
        manifest = json.loads(gzip.decompress(base64.b64decode(files[f'unit{n}.json'][1])))
        forests.update(row['forest_sha256'] for row in manifest['intervals'])
    assert forests==FORESTS
    for name in INPUTS:
        data = (ROOT/name).read_bytes()
        compile(data,name,'exec')
        files[name] = (digest(data),base64.b64encode(gzip.compress(data,mtime=0)).decode())
    head = src[:src.index('def run_unit(')]
    head = replace_once(head,assignment(head,'FILES'),f'FILES = {files!r}')
    head = replace_once(head,assignment(head,'WORKERS'),f'WORKERS = {WORKERS!r}')
    main = src[src.index('def main():'):src.index('        for name,(sha,b64) in FILES.items():')]
    main = replace_once(main,"print('V2V_CHARGE_QUARTET',worker,UNITS,'8 processes per unit',flush=True)",
                        "print('V2V_CHARGE_QUARTET',worker,UNITS,'16 processes per unit',flush=True)")
    program = head+(ROOT/'compact_charge_worker.py').read_text()+'\n'+main+"        execute(task,worker,root)\n\nif __name__=='__main__':\n    main()\n"
    compile(program,ENTRY,'exec')
    return program


def verify(c,t):
    parent = json.loads(PARENT.read_bytes())
    assert t['parent']==parent['task'] and t['script']['entry_point']==ENTRY
    source = t['script']['diff']
    pin = digest(source.encode())
    reg = json.loads((ROOT/f'resumed-activation-task-{pin[:12]}.json').read_bytes())
    assert reg['compact_charge'] is True and reg['source_sha256']==pin and reg['task']==t['id']
    assert reg['parent']==t['parent'] and reg['image']==t['container']['image']==parent['image']
    assert tuple(reg['units'])==FOUR_UNIT_BATCH and reg['processes_per_unit']==16 and tuple(reg['workers'])==WORKERS
    predecessor = c.get_task(t['parent'])['script']['diff']
    assert digest(predecessor.encode())==parent['source_sha256']
    # Both registered source snapshots remain verifiable after future kernel edits.
    def payload(script,name):
        return ast.literal_eval(ast.parse(assignment(script,name)).body[0].value)
    files = payload(source,'FILES')
    previous_files = payload(predecessor,'FILES')
    assert payload(source,'UNITS')==FOUR_UNIT_BATCH and tuple(payload(source,'WORKERS'))==WORKERS
    assert set(files)==set(previous_files)|set(INPUTS) and all(files[k]==v for k,v in previous_files.items())
    for name in INPUTS:
        body = gzip.decompress(base64.b64decode(files[name][1],validate=True))
        assert digest(body)==files[name][0]
    return pin


def main(dispatch):
    c = ClearML()
    p = c.get_task(json.loads(PARENT.read_bytes())['task'])
    program = build(p['script']['diff'])
    sha = digest(program.encode())
    t = register_derived_task(c,p,'V2V compact charge 14 41 50 59 16 processes each '+sha[:12],ENTRY,program)
    reg = dict(task=t['id'],source_sha256=sha,parent=p['id'],units=FOUR_UNIT_BATCH,processes_per_unit=16,
               compact_charge=True,workers=WORKERS,image=p['container']['image'])
    save_once(ROOT/f'resumed-activation-task-{sha[:12]}.json',encoded(reg))
    print(t['id'],t['status'],sha,flush=True)
    if dispatch and t['status']=='created':
        print('queue',enqueue_on_idle_four(c,t['id'],pool_hosts={'GPU4-2080ti':HOST}),flush=True)
    elif t['status'] in ('in_progress','completed'):
        from prepare_resumed_activation_task import collect
        print('verified receipts',collect(c,t,FOUR_UNIT_BATCH),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dispatch',action='store_true')
    main(parser.parse_args().dispatch)
