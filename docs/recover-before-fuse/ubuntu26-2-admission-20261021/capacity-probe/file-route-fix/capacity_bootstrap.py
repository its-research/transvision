"""ClearML four-A100 cache/scorer qualification, with no tracker execution."""
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit

os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
                  NVIDIA_TF32_OVERRIDE='0',TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0')
WORKER='10.100.34.18-A100:gpu4,5,6,7'
TEACHER='75f081a82a3a4d4eb115437c2e27e69c'
DEPENDENCY_PINS={'numpy':'1.26.4','scipy':'1.14.1','cryptography':'46.0.3','cffi':'2.1.1','pycparser':'3.0'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def safe(name):
    p=PurePosixPath(name)
    assert name and not p.is_absolute() and '\\' not in name and all(x not in ('','.','..') for x in name.split('/'))
    return p


def fetch(task_id,key,spec,destination):
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.get_task(task_id=task_id);artifact=task.artifacts[key]
    assert artifact.hash==spec['sha256'] and artifact.size==spec['bytes']
    parsed=urlsplit(artifact.url)
    assert parsed.scheme=='http' and parsed.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    destination=Path(destination);assert not destination.exists()
    partial=destination.with_name(destination.name+'.partial');h=hashlib.sha256();size=0
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        with http.get(parsed._replace(netloc='10.100.34.118:8081').geturl(),headers={'Accept-Encoding':'identity'},stream=True,
                      timeout=(15,120),allow_redirects=False) as response:
            response.raise_for_status();assert response.status_code==200
            assert response.headers.get('Content-Encoding','identity')=='identity'
            with partial.open('xb') as output:
                for data in response.iter_content(1024**2):
                    size+=len(data);assert size<=spec['bytes'];h.update(data);output.write(data)
    assert size==spec['bytes'] and h.hexdigest()==spec['sha256']
    partial.rename(destination)


def unpack(archive,rows,base,*,payload=False):
    expected={r['member']:r for r in rows} if isinstance(rows,list) else rows
    seen=set()
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            safe(member.name)
            assert member.isfile() and member.name in expected and member.name not in seen
            row=expected[member.name];assert member.size==row['bytes']
            if payload and row['kind']=='absolute_metadata':
                target=Path(row['original_path'])
                assert target.is_absolute() and ('..' not in target.parts)
                assert target.is_relative_to(Path('/Users/lbin/transvision/docs/recover-before-fuse')) or target.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse/artifacts'))
            else:target=base/member.name
            assert not any(p.is_symlink() for p in (target,*target.parents))
            target.parent.mkdir(parents=True,exist_ok=True)
            existing=target.exists()
            if existing:assert target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
            partial=target.with_name(target.name+'.restore.partial')
            output=None if existing else partial.open('xb')
            h=hashlib.sha256();size=0
            try:
                with source.extractfile(member) as stream:
                    for data in iter(lambda:stream.read(1024**2),b''):
                        size+=len(data);assert size<=row['bytes'];h.update(data)
                        if output:output.write(data)
            finally:
                if output:output.close()
            assert size==row['bytes'] and h.hexdigest()==row['sha256']
            if not existing:partial.rename(target)
            assert sha(target)==row['sha256'];seen.add(member.name)
    assert seen==set(expected)


def selected_weights(archive,base,plan):
    ck=json.loads((base/'checkpoint/checkpoint.json').read_text());safe(ck['weights']['path'])
    assert ck['weights']['path']=='weights.pt'
    expected={'training/final/checkpoint.json':plan['checkpoint_sha256'],
              'training/final/weights.pt':plan['weights_sha256']}
    seen=set();selected=set()
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            safe(member.name)
            assert member.name not in seen and (member.isdir() or member.isfile())
            assert PurePosixPath(member.name).parts[0]=='training';seen.add(member.name)
            if member.name not in expected:continue
            assert member.isfile()
            target=base/'checkpoint'/PurePosixPath(member.name).name
            h=hashlib.sha256();size=0;existing=target.exists()
            output=None if existing else target.open('xb')
            try:
                with source.extractfile(member) as stream:
                    for data in iter(lambda:stream.read(1024**2),b''):
                        size+=len(data);h.update(data)
                        if output:output.write(data)
            finally:
                if output:output.close()
            assert size==member.size and h.hexdigest()==expected[member.name] and sha(target)==expected[member.name]
            selected.add(member.name)
    assert selected==set(expected)


def check_restored_inputs(base,plan):
    for row in plan['cache_members']:
        target=base/row['member']
        assert target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
    for member,row in plan['payload_members'].items():
        target=Path(row['original_path']) if row['kind']=='absolute_metadata' else base/member
        assert target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']


def install_and_verify_dependencies(task,base,recipe):
    """Install offline into the interpreter which launches the actual workers."""
    import platform
    assert platform.system()=='Linux' and platform.machine()=='x86_64' and sys.version_info[:2]==(3,12)
    assert recipe['dependency_pins']==DEPENDENCY_PINS
    spec=recipe['runtime_dependencies']
    fetch(task.id,'runtime-dependencies',spec,base/'runtime-dependencies.tar.gz')
    members=recipe['dependency_members']
    assert len(members)==5
    assert all(name.startswith('runtime-wheels/') and Path(name).name.endswith('.whl') for name in members)
    unpack(base/'runtime-dependencies.tar.gz',members,base)
    command=[sys.executable,'-m','pip','install','--no-input','--no-index','--no-cache-dir','--force-reinstall',
             '--find-links',str(base/'runtime-wheels'),*[name+'=='+version for name,version in DEPENDENCY_PINS.items()]]
    installed=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
    if installed.returncode:
        raise RuntimeError('Offline dependency installation failed; code='+str(installed.returncode)+
                           '; output_sha256='+hashlib.sha256(installed.stdout.encode()).hexdigest())
    # A fresh child prevents an earlier imported package from hiding a stale
    # parent-process module after pip installation.
    program='''import hashlib, importlib, importlib.metadata, json, platform, sys
from pathlib import Path
import numpy, scipy, cryptography, cffi, pycparser, torch
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
names=['numpy','scipy','cryptography','cffi','pycparser']
print(json.dumps(dict(sys_executable=sys.executable,sys_prefix=sys.prefix,
 versions={n:importlib.metadata.version(n) for n in names},
 actual_import_files={n:importlib.import_module(n).__file__ for n in names},
 actual_import_sha256={n:hashlib.sha256(Path(importlib.import_module(n).__file__).read_bytes()).hexdigest() for n in names},
 torch=str(torch.__version__),torch_file=torch.__file__,CUDA_runtime=torch.version.cuda,
 CUDA_available=torch.cuda.is_available(),CUDA_devices=torch.cuda.device_count(),
 machine=platform.machine(),system=platform.system(),libc=platform.libc_ver())))'''
    checked=subprocess.run([sys.executable,'-c',program],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True,timeout=120)
    witness=json.loads(checked.stdout.strip().splitlines()[-1])
    assert witness['sys_executable']==sys.executable and witness['versions']==DEPENDENCY_PINS
    assert witness['actual_import_sha256']==recipe['dependency_import_sha256']
    assert witness['system']=='Linux' and witness['machine']=='x86_64'
    assert witness['torch']=='2.6.0+cu124' and witness['CUDA_runtime']=='12.4'
    assert witness['CUDA_available'] is True and witness['CUDA_devices']==4
    witness.update(offline_wheel_SHA_verified=True,pip_interpreter_matches_worker=True,
                   install_output_sha256=hashlib.sha256(installed.stdout.encode()).hexdigest())
    return witness


def verify_scoring_imports(base,plan):
    names=['paper_native_cache','paper_nominal_admission','paper_evaluation_policy',
           'forest_cache_stream','forest_tracking','forest_row_context',
           'forest_training_checkpoint','forest_training_data','forest_training']
    program='''import hashlib,importlib,json,sys
from pathlib import Path
base=Path(sys.argv[1]);names=json.loads(sys.argv[2]);sys.path[:0]=[str(base),str(base/'source')]
result={}
for name in names:
 module=importlib.import_module('transvision.models.event_track_v2x.'+name)
 path=Path(module.__file__).resolve();assert path.is_relative_to(base/'source')
 result[str(path.relative_to(base))]=hashlib.sha256(path.read_bytes()).hexdigest()
print(json.dumps(result))'''
    checked=subprocess.run([sys.executable,'-c',program,str(base),json.dumps(names)],
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,check=True,timeout=120)
    witness=json.loads(checked.stdout.strip().splitlines()[-1])
    assert len(witness)==9
    assert all(pin==plan['payload_members'][name]['sha256'] for name,pin in witness.items())
    return witness


def main():
    import datetime
    from clearml import Task
    assert os.environ.get('CLEARML_WORKER_ID') == 'ubuntu26-2:gpu0,1,2,3,4,5,6,7'
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='ubuntu26-2 frozen scorer capacity envelope 20261021',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
    recipe=json.loads(task.get_parameters()['General/recipe'])
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==recipe['bootstrap_sha256']
    base=Path('/opt/rbf-ubuntu26-2-scorer-capacity-20261021')
    assert not base.exists();base.mkdir()
    report=dict(task_id=task.id,started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),scientific_acceptance=False,formal_scorer_started=False,complete_workload_resource_admitted=False)
    stage='preflight-resources'
    try:
        spec=recipe['capacity_spec']
        assert spec['maximum_rows_per_case']==48000 and spec['retained_case_copies']==3
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used','--format=csv,noheader,nounits'],text=True,timeout=30)
        rows=[[v.strip() for v in row.split(',')] for row in raw.splitlines() if row.strip()]
        assert len(rows)==8 and {r[0] for r in rows}==set(spec['all_GPU_UUIDs'])
        assert all('2080 Ti' in r[1] and float(r[2])>=11000 for r in rows)
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True,timeout=30)
        assert not processes.strip(), 'capacity probe must not overlap other GPU compute'
        mem={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemAvailable:','MemTotal:'))}
        # Admission for this deliberately bounded diagnostic only. The original
        # full-scorer 64 GiB gate and resource limits are not edited here.
        planned=4*3*48000*16384+4*2*1024**3+8*1024**3
        assert mem['MemAvailable']>planned and len(os.sched_getaffinity(0))>=4
        assert shutil.disk_usage(base).free>64*1024**3
        report['initial_resources']=dict(memory=mem,planned_diagnostic_headroom_bytes=planned,GPU_rows=rows,compute_processes=processes,disk_free_bytes=shutil.disk_usage(base).free)
        assert 'torch' not in sys.modules
        os.environ['CUDA_VISIBLE_DEVICES']=','.join(spec['selected_GPU_UUIDs'])
        (base/'capacity-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
        stage='original-inputs-and-dependencies'
        fetch(task.id,'qualification-plan',recipe['qualification_plan'],base/'plan.json')
        plan=json.loads((base/'plan.json').read_text())
        assert plan['seed']==1337 and plan['world_size']==4
        report['dependencies']=install_and_verify_dependencies(task,base,recipe)
        fetch(task.id,'cache-archive',plan['cache_archive'],base/'cache.tar.gz')
        unpack(base/'cache.tar.gz',plan['cache_members'],base)
        fetch(task.id,'source-metadata',plan['source_metadata_archive'],base/'payload.tar.gz')
        unpack(base/'payload.tar.gz',plan['payload_members'],base,payload=True)
        weights=plan['weights_archive']
        assert str(Task.get_task(task_id=weights['task']).status)=='completed'
        fetch(weights['task'],weights['key'],weights,base/'training-archive.tar.gz')
        selected_weights(base/'training-archive.tar.gz',base,plan)
        check_restored_inputs(base,plan)
        report['sealed_imports']=verify_scoring_imports(base,plan)
        fetch(task.id,'capacity-program',recipe['capacity_program'],base/'capacity_envelope.py')
        stage='four-process-capacity-envelope'
        print(json.dumps(dict(stage=stage,task_id=task.id,scientific_acceptance=False)),flush=True)
        subprocess.run([sys.executable,'-u',str(base/'capacity_envelope.py'),str(base)],check=True,timeout=1800)
        report['ranks']=[json.loads((base/f'capacity-rank-{rank}/capacity.json').read_text()) for rank in range(4)]
        assert all(r['rows_per_copy']==48000 and r['retained_copies']==3 and not r['numeric_qualification'] for r in report['ranks'])
        check_restored_inputs(base,plan)
        report.update(completed=True,source_and_inputs_unchanged=True)
    except BaseException as error:
        report.update(completed=False,failed_stage=stage,error_type=type(error).__name__,error=str(error),automatic_retry=False)
        raise
    finally:
        report['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        path=base/'capacity-report.json';path.write_text(json.dumps(report,indent=2)+'\n')
        task.upload_artifact('capacity-report',artifact_object=path,wait_on_upload=True)
        print(json.dumps(report),flush=True)
    task.close()

if __name__=='__main__':main()
