"""Bind the full unit 35 resume and three isolated shared-prefix diagnostics to four GPU slots."""
import argparse
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session
import build_four_unit_batch as common

CASES=((35,69),(50,276),(59,285),(68,285))
HOST=('http','10.100.34.118:8081')
BASE_NAME='V2V units 35 50 59 68 independent four-slot resume and diagnostics '

CHILD="""
class SlotOutput:
    def __init__(self):
        self.artifacts=Task.get_task(task_id=DRAFT_ID).artifacts
    def upload_artifact(self,name,value,wait_on_upload):
        assert wait_on_upload is True and Path(name).name==name and name.startswith(UNIT_PREFIX)
        source=Path(value)
        assert source.is_file() and not source.is_symlink()
        os.link(source,Path(os.environ['V2V_SLOT_EXPORT'])/name)
        return True

def patch_runner(path):
    original=path.read_bytes()
    assert hashlib.sha256(original).hexdigest()==RUNNER_SOURCE_SHA
    assert original.count(FOUR_CARD_ASSERTION.encode())==1
    adapted=original.replace(FOUR_CARD_ASSERTION.encode(),SLOT_ASSERTION.encode())
    assert hashlib.sha256(adapted).hexdigest()==RUNNER_SHA
    path.write_bytes(adapted)
"""

def sha(b): return hashlib.sha256(b).hexdigest()

def read(p): return json.loads(p.read_bytes())

def bytes_ref(task,label,pin,download=True):
    a=task.artifacts[label]
    assert urlsplit(a.url)[:2]==HOST and (a.hash,a.size)==(pin['sha256'],pin['bytes'])
    ref=dict(task=task.id,key=label,sha256=a.hash,bytes=a.size)
    if not download: return ref,None
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    with requests.get(a.url,headers=headers,allow_redirects=False,stream=True,timeout=(15,120)) as r:
        r.raise_for_status()
        data=r.raw.read(a.size+1)
    assert len(data)==a.size and sha(data)==a.hash
    return ref,data


def bind_slot(w,u,e,assets):
    c=w/'unit35-event68-state-replay-candidate'
    stem=f'unit{u}-event{e}'
    job=read(c/'clearml-pinned-3090-resume-task.json' if u==35 else w/f'{stem}-clearml-task.json')
    task=Task.get_task(task_id=job['task_id'])
    assert str(task.status)=='created' and sha(task.data.script.diff.encode())==job['worker_sha256']
    wrapper=(c/'clearml_resume_worker_pinned_3090.py' if u==35 else w/f'{stem}-clearml-worker-pinned-3090.py').read_text()
    assert sha(wrapper.encode())==job['worker_sha256']
    caller=c/'resume_remaining_worker.py' if u==35 else w/f'run_unit{u}_event{e}_worker.py'
    if u==35:
        literal=next(n.args[0].args[0].value for n in ast.walk(ast.parse(wrapper))
                     if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='write_bytes'
                     and isinstance(n.func.value,ast.Name) and n.func.value.id=='runner')
        runner=base64.b64decode(literal,validate=True)
        assert sha(runner)==read(c/'pinned-3090-handoff-preflight.json')['worker_embedded_runner_sha256']
    else:
        runner=caller.read_bytes()
    inner=runner.decode()
    assert inner.count(common.FOUR)==1 and inner.count("device='cuda:0'")==1
    slot_runner=inner.replace(common.FOUR,common.ONE)
    compile(slot_runner,str(caller),'exec')
    if u==35:
        handoff=read(c/'pinned-3090-handoff-preflight.json')
        assert handoff['production_task']==job['task_id'] and handoff['worker_script_sha256']==job['worker_sha256']
        donor=Task.get_task(task_id=job['diagnostic_task'])
        assert str(donor.status)=='completed'
        proof=read(c/'clearml-pinned-3090-independent-readback.json')
        assert proof['task_id']==donor.id and proof['diagnostic_readback_passed'] and proof['committed_events']==69
        checkpoint,_=bytes_ref(donor,'unit35-diagnostic-copy.sqlite',proof['artifacts']['diagnostic-copy.sqlite'],False)
        assets_ref,raw_assets=bytes_ref(donor,'unit35-original-path-assets',dict(bytes=3589962,sha256='db02a9aad16c2705e062e289379aaa84cba02460dd29fb9bfaa3bb2997a7e685'))
        source_task=Task.get_task(task_id='61a3f9c034c64e0fa54b4d9ea578f378')
        overlay=read(c/'resume-registered-runtime-source-readback.json')
        package,raw_package=bytes_ref(source_task,'unit35-event68-inputs',dict(bytes=overlay['input_package_bytes'],sha256=overlay['input_package_sha256']))
        with tarfile.open(fileobj=io.BytesIO(raw_package)) as tar:
            raw_manifest=tar.extractfile('candidate/runtime-overlay-manifest.json').read()
            assert sha(raw_manifest)==overlay['members']['candidate/runtime-overlay-manifest.json']
            manifest=json.loads(raw_manifest)['sources']
            for name,pin in manifest.items():
                data=tar.extractfile('candidate/runtime-overlay/'+name).read()
                assert len(data)==pin['bytes'] and sha(data)==pin['sha256']
        assert manifest and base64.b64encode(runner).decode() in wrapper
        insert="        dep_pin = "
        runner_path="runner"
        outputs=['unit35-resume-log','unit35-complete-resume']
        history=handoff['expected_prefix_sha256']
        storage=10*1024**3
    else:
        pins=next(ast.literal_eval(n.value) for n in ast.parse(wrapper).body if isinstance(n,ast.Assign)
                  and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='PINS')
        donor=Task.get_task(task_id=pins['producer'])
        checkpoint,_=bytes_ref(donor,pins['partial']['name'],pins['partial'],False)
        assets_ref,raw_assets=bytes_ref(task,'nominal-original-path-assets',pins['nominal'])
        package,code=bytes_ref(task,'diagnostic-code',pins['code'])
        with tarfile.open(fileobj=io.BytesIO(code)) as tar:
            assert tar.extractfile('candidate/'+caller.name).read()==runner
        hist=read(w/f'{stem}-independent-history-source.json')
        assert hist['events']==e and hist['source_task']==donor.id and hist['source_db']==pins['db']
        history=hist['history_sha256']
        insert="        output = root/'output'"
        runner_path=f"root/'candidate/{caller.name}'"
        outputs=['unit'+str(u)+'-'+n for n in ('diagnostic-log','transaction-start.json','terminal.json','prediction.json','audit.json','diagnostic-copy.sqlite')]
        storage=6*1024**3
    items=json.loads(raw_assets)
    for item in items:
        raw=base64.b64decode(item['base64'],validate=True)
        assert len(raw)==item['bytes'] and sha(raw)==item['sha256']
        assert assets.setdefault(item['path'],item['sha256'])==item['sha256'],item['path']
    assert wrapper.count(insert)==1
    wrapper=wrapper.replace(insert,"        patch_runner("+runner_path+")\n"+insert)
    begin=wrapper.index('    assert torch.cuda.is_available()')
    end=wrapper.index('\n',wrapper.index("    print('RTX 3090 CUDA",begin))
    wrapper=wrapper[:begin]+common.ONE+wrapper[end:]
    assert wrapper.count('task = Task.init()')==1 and wrapper.count('def main():')==1
    constants=dict(DRAFT_ID=task.id,UNIT_PREFIX=f'unit{u}-',RUNNER_SOURCE_SHA=sha(runner),
                   RUNNER_SHA=sha(slot_runner.encode()),FOUR_CARD_ASSERTION=common.FOUR,SLOT_ASSERTION=common.ONE)
    preamble='\n'.join(k+' = '+repr(v) for k,v in constants.items())+'\n'+CHILD
    wrapper=wrapper.replace('def main():',preamble+'\ndef main():').replace('task = Task.init()','task = SlotOutput()')
    compile(wrapper,'slot-worker.py','exec')
    spec=dict(draft_id=task.id,draft_sha256=job['worker_sha256'],slot_worker_sha256=sha(wrapper.encode()),
              original_runner_sha256=sha(runner),runner_sha256=sha(slot_runner.encode()),assets=assets_ref,
              package=package,checkpoint=checkpoint,historical_events=69 if u==35 else e,history_sha256=history,
              event=e,outputs=outputs,copy_and_source_bytes=storage)
    return spec,wrapper


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--register-created',action='store_true')
    args=p.parse_args()
    w=args.work.resolve()
    out=args.output.resolve()
    out.mkdir(exist_ok=True)
    specs,wrappers,asset_paths={},{},{}
    for u,e in CASES:
        specs[u],wrappers[u]=bind_slot(w,u,e,asset_paths)
    common.CASES=CASES
    def already_bound(work,u,e,assets,items):
        if u!=35:
            spec=specs[u]
            source=(w/f'unit{u}-event{e}-clearml-worker-pinned-3090.py').read_text()
            pin=next(ast.literal_eval(n.value)['seed'] for n in ast.parse(source).body if isinstance(n,ast.Assign) and n.targets[0].id=='PINS')
            assert pin['sha256'] in {v['sha256'] for v in items.values()}
        assets.update(asset_paths)
        return specs[u]
    common.unit_inputs=already_bound
    runtime="SLOT_WORKERS="+repr(wrappers)+"\n"+(Path(__file__).parent/'resume_diagnostic_slots.py').read_text()
    payload,_,_=common.worker(w,runtime)
    worker_sha=sha(payload.encode())
    proof=dict(worker_sha256=worker_sha,slots=specs,shared_immutable_asset_paths=asset_paths)
    files={'worker.py':payload,'dependency-preflight.json':json.dumps(proof,indent=2)}
    from resume_diagnostic_readers import generate
    files.update(generate(w,out,worker_sha,specs))
    for name,s in files.items():
        f=out/name
        if name.endswith('.py'): compile(s,str(f),'exec')
        if f.exists(): assert f.read_text()==s,f
        else:
            with f.open('x') as dest: dest.write(s)
    if args.register_created:
        import inspect
        source=inspect.getsource(common.register_created)
        source=source.replace('V2V units 5 23 32 77 four single-GPU original-feature diagnostics ',BASE_NAME)
        source=source.replace('v2v-four-unit-diagnostics.py','v2v-four-unit-resume-diagnostics.py')
        assert BASE_NAME in source
        env=dict(vars(common))
        exec(compile(source,'register-created','exec'),env)
        result=env['register_created'](out,payload)
        receipt=out/'created-task.json'
        if receipt.exists(): assert read(receipt)['id']==result['id']
        else:
            with receipt.open('x') as stream: json.dump(result,stream,indent=2)
        print(json.dumps(result))
    print('Verified original inputs, runtime, history and',len(asset_paths),'shared paths')
if __name__=='__main__': main()
