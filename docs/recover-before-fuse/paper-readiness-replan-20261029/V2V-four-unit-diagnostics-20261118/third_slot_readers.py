"""Bind independent readers to a single unit's archive once its slot has terminated."""
import ast
from pathlib import Path

from resume_diagnostic_readers import HEADER

FROZEN="""
def compare_frozen(root,unit,ordinal,pin,event):
    import os,subprocess
    oracle=root/'diagnostic-oracle.py'
    oracle.write_text(PROBE)
    namespace=WORK.parent/'rbf-approved-V2V-unit6-control-preparation-20261101/namespace'
    cmd=['docker','run','--rm','--pull','never','--network','none','--read-only','--tmpfs','/tmp',
         '--user',f'{os.getuid()}:{os.getgid()}','-v',f'{namespace}:/Volumes/Data/test/recover-before-fuse:ro',
         '-v',f'{WORK}/pinned-original-paths/docs:/Users/lbin/transvision/docs:ro','-v',f'{root}:/data:ro',
         '--entrypoint','python3','e5b249d993f9','-Bu','/data/diagnostic-oracle.py',str(unit),str(ordinal),pin]
    result=json.loads(subprocess.check_output(cmd,text=True).splitlines()[-1])
    assert result['event_id']==event and result['unit']==unit and result['event_ordinal']==ordinal
    assert result['atol']==result['rtol']==1e-8
    return result
"""
SIMPLE="""
import shutil,tempfile
def fetch(a,destination):
    assert urlsplit(a.url)[:2]==('http','10.100.34.118:8081')
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    with requests.get(a.url,headers=headers,allow_redirects=False,stream=True,timeout=(15,120)) as r,destination.open('xb') as out:
        r.raise_for_status()
        h=hashlib.sha256()
        for block in r.iter_content(1024**2):
            assert out.tell()+len(block)<=a.size
            h.update(block)
            out.write(block)
        assert out.tell()==a.size and h.hexdigest()==a.hash
"""

def build(work,sha,specs):
    header=HEADER.replace('SLOTS={35,50,59,68}','SLOTS={14,41,43,53}')
    header=header.replace("receipt['slot_worker_sha256']==spec['slot_worker_sha256'] and ","receipt['input_sha256']==spec['sha256'] and ")
    header=header.replace("a=t.artifacts[name]","a=t.artifacts[name if unit==43 else f'unit{unit}-{name}']")
    oracle=next(ast.literal_eval(n.value) for n in ast.parse((work/'verify-units5-23-32-original-features.py').read_text()).body
                if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='probe' for t in n.targets))
    head='BATCH_SHA='+repr(sha)+'\n'+header+'\nWORK=Path('+repr(str(work))+')\nPROBE='+repr(oracle)+'\n'+FROZEN
    c=work/'unit41-event275-materialized-prefix-candidate'
    src=(c/'readback_clearml_pinned_3090.py').read_text()
    i=src.index('here=Path')
    j=src.index('names=(',i)
    src=src[:i]+f"""here=Path({str(c)!r})
def read(p):return json.loads(p.read_bytes())
binding=read(here/'source-binding.json')
original=read(WORK/'unit41-failed-partial-stream-readback.json')
task,spec,receipt=slot(41)
assert Task.get_task(task_id=spec['source_task']).artifacts['unit41-event275-inputs'].hash==spec['sha256']
"""+src[j:]
    src=src.replace("report=dict(task_id=", """    feature=compare_frozen(root,41,275,refs['diagnostic-copy.sqlite']['sha256'],binding['event_id'])
assert all(refs[n]==p for n,p in receipt['artifacts'].items())
report=dict(slot_receipt=receipt,feature_probe=feature,independent_numeric_passed=feature['passed'],whole_unit_accepted=False,task_id=""")
    src=src.replace("here/'clearml-pinned-3090-independent-readback.json'","WORKDIR/'unit41-diagnostic-readback.json'")
    readers={'readback_41.py':head+src}
    c=work/'unit53-event68-state-replay-candidate'
    src=(c/'readback_clearml_pinned_3090.py').read_text()
    i=src.index('here=Path');j=src.index("while shutil.disk_usage(",i)
    src=src[:i]+f"""here=Path({str(c)!r})
sys.path.insert(0,str(here))
prep=json.loads((here/'preparation-receipt.json').read_bytes())
task,spec,receipt=slot(53)
assert Task.get_task(task_id=spec['draft_id']).artifacts['unit53-event68-inputs'].hash==spec['sha256']
"""+src[j:]
    src=src.replace("out=dict(task_id=", """assert refs==receipt['artifacts']
out=dict(slot_receipt=receipt,whole_unit_accepted=False,task_id=""")
    src=src.replace("here/'clearml-pinned-3090-independent-readback.json'","WORKDIR/'unit53-diagnostic-readback.json'")
    readers['readback_53.py']=head+src
    c=work/'unit14-event273-shared-prefix-single-event'
    checker=(c/'readback_event273.py').read_text()
    checker=checker[:checker.index("if __name__=='__main__':")]
    checker=checker.replace("len(start['cards'])==4","len(start['cards'])==1")
    readers['readback_14.py']=head+SIMPLE+checker+"""
task,spec,receipt=slot(14)
required=sum(v['bytes'] for v in receipt['artifacts'].values())
while shutil.disk_usage('/dev/shm').free<required+32*1024**2: time.sleep(30)
with tempfile.TemporaryDirectory(prefix='v2v-unit14-slot-',dir='/dev/shm') as tmp:
    d=Path(tmp)
    for name in spec['outputs']:
        fetch(task.artifacts['unit14-'+name],d/name)
    pin=receipt['artifacts']['diagnostic-copy.sqlite']['sha256']
    assert read(d/'transaction-start.json')['slot_gpu_uuid']==read(d/'terminal.json')['slot_gpu_uuid']==receipt['gpu_uuid']
    result=check(d,pin)
    result['feature_probe']=compare_frozen(d,14,273,pin,result['event_id'])
    result.update(independent_numeric_passed=result['feature_probe']['passed'],slot_receipt=receipt,task_id=task.id)
    with (WORKDIR/'unit14-diagnostic-readback.json').open('x') as out: json.dump(result,out,indent=2)
print(json.dumps(result),flush=True)
"""
    for f,s in readers.items(): compile(s,f,'exec')
    return readers

def cuda_reader(work,sha,spec):
    import hashlib
    import json
    directory=work/'unit43-official-cuda-distinction-slot'
    receipt=directory/'pinned-cpu-independent-test/readback.json'
    def digest(file):return hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest(receipt)=='d0f5db7c636302a7a6648b2583abaa312b3927d44cdcf14695692b76a01b4591'
    control=json.loads(receipt.read_bytes())
    assert control['kind']=='pinned_cpu_readback_control' and control['observed_outcome']=='guard_reproduced'
    assert control['formal_unit_acceptance'] is False and control['worker_sha256']==spec['slot_worker_sha256']
    assert control['science']['new_observations']==128 and control['science']['factor_entries']==1146
    negative=directory/'reader-negative-controls.json'
    assert digest(negative)=='a0466f38989c5689a3445f9001d54a2277dd0026c030265092034d8c773f37ff'
    checker=directory/'readback43.py'
    verifier=directory/'independent_numeric.py'
    assert control['independent_reader_sha256']==digest(checker)
    header=HEADER.replace('SLOTS={35,50,59,68}','SLOTS={14,41,43,53}')
    header=header.replace("a=t.artifacts[name]","a=t.artifacts[name if unit==43 else f'unit{unit}-{name}']")
    script='BATCH_SHA='+repr(sha)+'\n'+header+'\nimport subprocess\n'
    script+=f"""task,spec,receipt=slot(43)
checker=Path({str(checker)!r})
assert hashlib.sha256(checker.read_bytes()).hexdigest()=={digest(checker)!r}
assert hashlib.sha256(Path({str(verifier)!r}).read_bytes()).hexdigest()=={digest(verifier)!r}
out=WORKDIR/'unit43-independent-cuda-comparison'
subprocess.run([sys.executable,'-Bu',str(checker),'--task-id',task.id,'--batch-worker-sha256',BATCH_SHA,'--output',str(out)],cwd=WORKDIR.parent,check=True)
record=json.loads((out/'readback.json').read_bytes())
assert record['observed_outcome'] in ('guard_reproduced','committed_event47') and record['kind']=='registered_cuda_slot_readback'
assert record['registered_task']==task.id and record['gpu_uuid']==receipt['gpu_uuid'] and record['formal_unit_acceptance'] is False
"""
    return dict(worker_sha256=spec['slot_worker_sha256'],official_cpu_preflight_sha256=digest(directory/'cpu-preflight.json'),
                pinned_cpu_comparison_sha256=digest(receipt),reader_negative_controls_sha256=digest(negative),independent_reader_sha256=digest(checker),numerical_checker_sha256=digest(verifier)),script
