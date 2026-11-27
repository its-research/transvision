"""Exercise the frozen schedule, nominal cache and checkpoint binding without running a GPU event."""
import ast
import base64
import hashlib
import json
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import third_slot_sources as sources

PROBE="""
import hashlib,importlib.metadata,json,sqlite3,sys,types
from pathlib import Path
import torch
assert not torch.cuda.is_available()
expected={'cffi':'2.1.1','cryptography':'46.0.3','numpy':'1.26.4','pycparser':'3.0','scipy':'1.14.1'}
assert {k:importlib.metadata.version(k) for k in expected}==expected
assert torch.__version__=='2.6.0+cu124' and torch.version.cuda=='12.4'
root=Path('/inputs')
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
metadata=read(root/'cases.json')
for index,spec in metadata.items():
    unit=int(index);u=spec['unit'];runtime=root/spec['runtime']
    names=read(root/spec['manifest'])['sources']
    assert len(names)==151
    for path,pin in names.items():
        f=runtime/path
        assert f.stat().st_size==pin['bytes'] and sha(f)==pin['sha256']
    for name in list(sys.modules):
        if name=='transvision' or name.startswith('transvision.'): del sys.modules[name]
    for name in ('transvision','transvision.models','transvision.models.event_track_v2x'):
        m=types.ModuleType(name);m.__path__=[str(runtime.joinpath(*name.split('.')))];sys.modules[name]=m
    from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
    from transvision.models.event_track_v2x.paper_nominal_admission import validate
    from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
    seed=Path('/seeds')/f"seed{u['seed']}"
    case=read(seed/'deployment-plan.json')['cases'][u['case_index']]
    lines=(seed/case['schedule']).read_bytes().splitlines(keepends=True)
    assert hashlib.sha256(b''.join(lines)).hexdigest()==u['full_schedule_sha256']
    cut=[lines[i] for i in u['event_indices']]
    assert hashlib.sha256(b''.join(cut)).hexdigest()==u['partition_original_bytes_sha256']
    ev=json.loads(cut[spec['ordinal']]);assert ev['event_id']==spec['event_id']
    cfg=read(seed/case['configuration'])
    cache=NativePaperCache(seed/'cache',u['cache_manifest_sha256'])
    validate(cache,[json.loads(raw) for raw in lines],cfg,seed/case['nominal_admission'],case['original_bindings']['nominal_admission']['sha256'])
    _,checkpoint=load_identity_checkpoint(seed/'checkpoint',u['checkpoint_sha256'],config=PaperForestTrackingConfig(**cfg['state']),device='cpu')
    assert checkpoint['seed']==u['seed'] and checkpoint['frozen_cache_identity']==frozen_cache_identity(cache)
    print(json.dumps(dict(unit=unit,event_id=ev['event_id'],source_runtime_files=len(names),official_schedule_events=len(lines),
        checkpoint_sha256=u['checkpoint_sha256'],cache_manifest_sha256=u['cache_manifest_sha256'],gpu_used=False,step_calls=0,
        torch=torch.__version__,cuda=torch.version.cuda,versions=expected)),flush=True)
"""
def main():
    w=Path.cwd()
    root=w.parent
    probe=w/'units14-41-43-53-four-slot-preview'
    scope=root/'rbf-V2V-unit14-failure-readback-20261112'
    staging=Path('/dev/shm/v2v-unit43-upstream-prefix-20261118/batch-shared-preflight')
    assets={}
    _,_,rows=sources.unit14(w,assets)
    spec41,_,_=sources.unit41(w,assets)
    spec53,_,_=sources.unit53(w,assets)
    inventory=json.loads((root/'rbf-approved-V2V-unit6-control-preparation-20261101/namespace/V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json').read_bytes())['units']
    with tempfile.TemporaryDirectory(prefix='v2v-three-slot-no-cuda-',dir='/dev/shm') as z:
        d=Path(z)
        seed=d/'seed1337'
        sources_orig=scope/'seed1337-original-replay-inputs.tar.gz'
        with tarfile.open(sources_orig) as t:t.extractall(seed,filter='data')
        with tarfile.open(Path(sources.read(w/'unit41-event275-materialized-prefix-candidate/worker-package-receipt.json')['path'])) as t:t.extractall(d/'41',filter='data')
        ref=spec53['base']
        _,raw=sources.registered(ref['task'],ref['key'],ref)
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            for m in t:
                if m.name.startswith('candidate/runtime-overlay'): t.extract(m,d/'53',filter='data')
        with tarfile.open(Path(sources.read(w/'unit53-event68-state-replay-candidate/worker-package-receipt.json')['path'])) as t:
            for m in t:
                if m.name.startswith('candidate53/'): t.extract(m,d/'53',filter='data')
        specs={}
        specs[14]=dict(runtime='14/runtime',manifest='14/manifest.json',ordinal=273,
             event_id=sources.read(w/'unit14-event273-shared-prefix-single-event/candidate-preflight.json')['event_id'])
        specs[41]=dict(runtime='41/candidate41/runtime',manifest='41/candidate41/runtime-manifest.json',ordinal=275,
             event_id=sources.read(w/'unit41-event275-materialized-prefix-candidate/source-binding.json')['event_id'])
        specs[53]=dict(runtime='53/candidate/runtime-overlay',manifest='53/candidate/runtime-overlay-manifest.json',ordinal=68,
             event_id=sources.read(w/'unit53-event68-state-replay-candidate/preparation-receipt.json')['event_id'])
        for u,p in specs.items(): p['unit']=inventory[u]
        (d/'14').mkdir()
        shutil.copytree(w/'unit14-shared-retired-prefix-reopen/runtime',d/'14/runtime')
        shutil.copyfile(scope/'actual-production-runtime-manifest',d/'14/manifest.json')
        (d/'cases.json').write_text(json.dumps(specs))
        (d/'probe.py').write_text(PROBE)
        paths=[]
        for i,row in enumerate(rows):
            x=d/f'asset{i}';x.write_bytes(base64.b64decode(row['base64'],validate=True))
            paths+=['--mount',f"type=bind,source={x},target={row['path']},readonly"]
        cmd=['docker','run','--rm','--pull','never','--network','none','--read-only','--tmpfs','/tmp','--tmpfs','/pins:exec,mode=1777',
             '--user',f'{os.getuid()}:{os.getgid()}','-v',f'{d}:/inputs:ro','-v',f'{seed}:/seeds/seed1337:ro',
             '-v',f'{staging}/seed2027:/seeds/seed2027:ro','-v',f'{staging}/dependencies/runtime-wheels:/wheels:ro',*paths,
             '--entrypoint','sh','e5b249d993f9','-ec',
             'python -m pip install --no-index --no-deps --no-input --no-cache-dir --target /pins /wheels/*.whl >/dev/null; PYTHONPATH=/pins python -Bu /inputs/probe.py']
        result=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        print(result.stdout[-2200:],flush=True);result.check_returncode()
        verified=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"unit":')]
        assert [row['unit'] for row in verified]==[14,41,53]
        (probe/'three-slot-official-image-cpu-preflight.json').write_text(json.dumps(verified,indent=2))
if __name__=='__main__':main()
