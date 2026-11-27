"""Prepare the four-slot unit 14/41/43/53 batch and bind all readers before registration."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys

from clearml import Task
import build_four_unit_batch as common
import third_slot_sources as sources
import third_slot_readers as readers

CASES=((14,273),(41,275),(43,47),(53,68))
NAME='V2V units 14 41 43 53 four-slot original-runtime event diagnostics '

def sha(b): return hashlib.sha256(b).hexdigest()
def read(p): return json.loads(p.read_bytes())

def generated(work):
    work=work.resolve()
    specs,embedded14,assets={},None,{}
    spec14,embedded14,_=sources.unit14(work,assets)
    spec41,_,_=sources.unit41(work,assets)
    spec53,_,_=sources.unit53(work,assets)
    c=work/'unit43-official-cuda-distinction-slot'
    sys.path.insert(0,str(c))
    from slot43_provider import build_slot43
    spec43,wrapper=build_slot43(work)
    task=Task.get_task(task_id=spec43['source_task'])
    assert str(task.status)=='failed' and spec43['historical_events']==47
    assert spec43['seed_sha256']==sources.gate_items(work)['seed2027']['sha256']
    assert spec43['assets']==spec53['nominal']
    assert spec43['slot_worker_sha256']==sha(wrapper.encode())
    assert spec43['formal_unit_acceptance'] is False
    sources.bytes_ref(task,spec43['source_artifact']['name'],spec43['source_artifact'],False)
    spec43.update(draft_id=task.id,draft_sha256=sha(task.data.script.diff.encode()),allowed_states=['failed'],sha256=spec43['source_member']['sha256'])
    specs={14:spec14,41:spec41,43:spec43,53:spec53}
    common.CASES=CASES
    def existing(w,u,e,shared,items):
        shared.update(assets)
        return specs[u]
    common.unit_inputs=existing
    code=Path(__file__).parent
    base=(code/'batch_slots.py').read_text()
    stage=next(ast.get_source_segment(base,n) for n in ast.parse(base).body if isinstance(n,ast.FunctionDef) and n.name=='stage_slot')
    scope="ASSET_SHA="+repr(assets)+"\nEMBEDDED14="+repr(embedded14)+"\nSOURCE43="+repr(wrapper)+"\n"
    runtime=scope+stage+'\n'+(code/'third_slot_runtime.py').read_text()
    payload,_,_=common.worker(work,runtime)
    old="assert str(draft.status)=='created' and sha_code(draft.data.script.diff)==spec['draft_sha256']"
    assert payload.count(old)==1
    payload=payload.replace(old,"assert str(draft.status) in spec['allowed_states'] and sha_code(draft.data.script.diff)==spec['draft_sha256']")
    compile(payload,'third-four-slot-worker.py','exec')
    worker_sha=sha(payload.encode())
    proof=dict(worker_sha256=worker_sha,event_only=True,slots=specs,shared_immutable_asset_paths=assets)
    files={'worker.py':payload,'dependency-preflight.json':json.dumps(proof,indent=2)}
    files.update(readers.build(work,worker_sha,specs))
    return files,proof

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--register-created',action='store_true')
    a=ap.parse_args()
    work=a.work.resolve()
    out=a.output.resolve()
    files,proof=generated(work)
    if a.register_created:
        provider=work/'unit43-official-cuda-distinction-slot'
        from third_slot_readers import cuda_reader
        trio_path=work/'units14-41-43-53-four-slot-preview/three-slot-official-image-cpu-preflight.json'
        trio=read(trio_path)
        assert [r['unit'] for r in trio]==[14,41,53] and all(r['step_calls']==0 and r['source_runtime_files']==151 for r in trio)
        proof['three_slot_cpu_preflight_sha256']=sha(trio_path.read_bytes())
        verified,script=cuda_reader(work,proof['worker_sha256'],proof['slots'][43])
        files['readback_43.py']=script
        proof['cuda_43_preflight']=verified
        files['dependency-preflight.json']=json.dumps(proof,indent=2)
    out.mkdir(exist_ok=True)
    for name,s in files.items():
        if name.endswith('.py'): compile(s,name,'exec')
        p=out/name
        if p.exists(): assert p.read_text()==s,p
        else:
            with p.open('x') as f:f.write(s)
    if a.register_created:
        assert all((out/f'readback_{u}.py').is_file() for u,e in CASES)
        source=inspect.getsource(common.register_created).replace('V2V units 5 23 32 77 four single-GPU original-feature diagnostics ',NAME)
        source=source.replace('v2v-four-unit-diagnostics.py','v2v-four-unit-14-41-43-53-diagnostics.py')
        assert NAME in source
        ns=dict(vars(common))
        exec(compile(source,'register-created','exec'),ns)
        job=ns['register_created'](out,files['worker.py'])
        target=out/'created-task.json'
        if target.exists(): assert read(target)['id']==job['id']
        else:
            with target.open('x') as f:json.dump(job,f,indent=2)
        print(json.dumps(job))
    print('registered dependency preflight passed for',list(proof['slots']),len(proof['shared_immutable_asset_paths']),'canonical paths')
if __name__=='__main__': main()
