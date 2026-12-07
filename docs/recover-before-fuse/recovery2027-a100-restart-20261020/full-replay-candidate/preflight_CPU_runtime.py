"""Selected Linux CPU runtime and full input admission; no replay-output checks.

Retains all restored bytes and failures. Never changes process resource limits,
starts numerical replay verification, or stops another task.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import datetime
import hashlib
import io
import json
import multiprocessing
from pathlib import Path, PurePosixPath
import platform
import resource
import shutil
import subprocess
import sys
import tarfile
import time

REPO = Path('/Users/lbin/transvision')
EVIDENCE = Path('/Volumes/Data/test/recover-before-fuse')
HERE = REPO/'docs/recover-before-fuse/recovery2027-a100-restart-20261020/full-replay-candidate'
TEACHER = '2642a57055da45d19d817b131d84fac1'
TEACHER_FREE = 454501766510
INPUT_BARRIER = None


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def restore_sources(raw, manifest, namespace=Path('/')):
    assert digest(raw) == manifest['archive_sha256'] and len(raw) == manifest['archive_bytes']
    namespace = Path(namespace).absolute()
    assert namespace.is_dir() and not any(p.is_symlink() for p in (namespace, *namespace.parents))
    rows = {r['member']: r for r in manifest['files']}
    assert len(rows) == len(manifest['files'])
    targets, payload = set(), {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as source:
        for member in source:
            assert member.isfile() and member.name in rows and member.name not in payload
            row = rows[member.name]
            path = Path(row['original_path'])
            assert path.is_relative_to(REPO) or path.is_relative_to(EVIDENCE/'source-freezes')
            relative = str(path).lstrip('/')
            assert path.is_absolute() and '..' not in PurePosixPath(relative).parts
            assert relative not in targets
            target = namespace/relative
            assert not any(p.is_symlink() for p in (target, *target.parents))
            value = source.extractfile(member).read()
            assert len(value) == row['bytes'] == member.size and digest(value) == row['sha256']
            if target.exists():
                assert target.is_file() and target.read_bytes() == value
            targets.add(relative)
            payload[member.name] = (target, value)
    assert set(payload) == set(rows)
    for target, value in payload.values():
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_name(target.name+'.source-restore.partial')
            with partial.open('xb') as stream: stream.write(value)
            partial.rename(target)
        assert target.read_bytes() == value
    return dict(files=len(payload),bytes=sum(len(v) for _,v in payload.values()),full_byte_readback=True)


def snapshot(root):
    files = {}
    for name in ('cpu.max','memory.max','memory.current','memory.swap.max','memory.swap.current'):
        path = Path('/sys/fs/cgroup')/name
        files[name] = path.read_text().strip() if path.exists() else None
    mem = {line.split(':')[0]: int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
           if line.split(':')[0] in ('MemAvailable','MemTotal','SwapFree','SwapTotal')}
    return dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                CPU_affinity=sorted(os.sched_getaffinity(0)),cgroup=files,meminfo=mem,
                pressure={n:(Path('/proc/pressure')/n).read_text() for n in ('cpu','memory','io')},
                disk_free_bytes=shutil.disk_usage(root).free,resource_caps_added=False)


def initialize_input_worker(barrier):
    global INPUT_BARRIER
    INPUT_BARRIER = barrier


def input_worker(request):
    rank, checkpoint, expected = request
    sys.path.insert(0,str(HERE))
    from load_recovery_off_oracles import load
    loaded=load()
    INPUT_BARRIER.wait(timeout=120)
    started=time.monotonic()
    admission=loaded['cache_module'].CacheAdmission(2027,Path(checkpoint))
    assert admission.binding == expected
    assert len(admission.events)==46 and sum(map(len,admission.events.values()))==7445
    return dict(rank=rank,PID=os.getpid(),input_binding=admission.binding,
                elapsed_seconds=time.monotonic()-started,
                max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                software=loaded['software'],real_replay_output_checks=0)


@contextmanager
def artifact_stream(task_id,key,expected):
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit
    artifact=Task.get_task(task_id=task_id).artifacts[key]
    assert artifact.hash==expected['sha256'] and artifact.size==expected['bytes']
    url=urlsplit(artifact.url)
    assert url.scheme=='http' and url.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        with http.get(artifact.url,headers={'Accept-Encoding':'identity'},stream=True,
                      timeout=(15,120),allow_redirects=False) as response:
            response.raise_for_status();assert response.status_code==200
            assert response.headers.get('Content-Encoding','identity').lower()=='identity'
            response.raw.decode_content=False
            yield response.raw


def small_asset(task,key,expected):
    assert expected['bytes'] <= 32*1024**2
    with artifact_stream(task,key,expected) as stream:
        value=stream.read(expected['bytes']+1)
    assert len(value)==expected['bytes'] and digest(value)==expected['sha256'], json.dumps(dict(
        artifact=key,expected_bytes=expected['bytes'],actual_bytes=len(value),
        expected_sha256=expected['sha256'],actual_sha256=digest(value)))
    return value


def main():
    from clearml import Task
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Independent-CPU',
                   task_name='full46 recovery2027 A100 CPU input runtime admission 20261021',
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
    plan=json.loads(task.get_parameters()['General/plan'])
    assert platform.system()=='Linux' and platform.machine()=='x86_64'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    root=Path('/opt/rbf-full46-CPU-input-admission-20261021')
    assert not root.exists();root.mkdir()
    report=dict(task_id=task.id,plan=plan,phases={},scientific_acceptance=False)
    def save():
        (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    stage='resources-before-inputs'
    try:
        report['resources_before']=snapshot(root)
        gpu_text=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=30)
        visible={line.strip() for line in gpu_text.splitlines() if line.strip()}
        assert visible==set(plan['expected_GPU_UUIDs'])
        processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
                                           '--format=csv,noheader'],text=True,timeout=30)
        occupied=[line for line in processes.splitlines() if line.split(',')[0].strip() in visible]
        report['physical_GPU_observation']=dict(visible_UUIDs=sorted(visible),processes_on_selected_GPUs=occupied,
                                                CPU_job_CUDA_disabled=True)
        assert not occupied
        reserve=TEACHER_FREE if str(Task.get_task(task_id=TEACHER).status)=='in_progress' else 0
        report['teacher_free_space_reserve_bytes']=reserve
        assert report['resources_before']['disk_free_bytes'] > reserve+plan['restored_input_bytes']+plan['source_bytes']+plan['metadata_bytes']
        assert len(report['resources_before']['CPU_affinity']) >= 4
        import torch,numpy
        assert not torch.cuda.is_available() and torch.cuda.device_count()==0
        report['runtime']=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=numpy.__version__,CUDA_available=False)
        stage='source-restore'
        specs=plan['assets']
        manifest=json.loads(small_asset(task.id,'source-manifest',specs['source-manifest']))
        report['phases'][stage]=restore_sources(small_asset(task.id,'source-archive',specs['source-archive']),manifest)
        sys.path.insert(0,str(HERE))
        from restore_CPU_inputs import restore,cache_rows,sidecar_rows
        preparation=json.loads(small_asset(task.id,'input-preparation',specs['input-preparation']))
        members_raw=small_asset(task.id,'input-members',specs['input-members'])
        assert digest(members_raw)==preparation['input_manifest_sha256']
        members=json.loads(members_raw)
        assert preparation['raw_cache_artifact']==plan['cache_archive']
        EVIDENCE.mkdir(parents=True,exist_ok=True)
        assert EVIDENCE.stat().st_dev==root.stat().st_dev
        stage='sidecar-restore'
        with artifact_stream(task.id,'input-sidecars',specs['input-sidecars']) as stream:
            report['phases'][stage]=restore(stream,sidecar_rows(members,preparation),namespace=EVIDENCE,
                archive_bytes=specs['input-sidecars']['bytes'],archive_sha256=specs['input-sidecars']['sha256'])
        save();print(json.dumps(dict(stage=stage,complete=True)),flush=True)
        stage='cache-restore'
        cache=plan['cache_archive']
        with artifact_stream(cache['task'],cache['key'],cache) as stream:
            report['phases'][stage]=restore(stream,cache_rows(members,preparation),namespace=EVIDENCE,
                archive_bytes=cache['bytes'],archive_sha256=cache['sha256'])
        save();print(json.dumps(dict(stage=stage,complete=True)),flush=True)
        stage='four-process-input-admission'
        context=multiprocessing.get_context('spawn')
        with ProcessPoolExecutor(max_workers=4,mp_context=context,initializer=initialize_input_worker,
                                 initargs=(context.Barrier(4),)) as pool:
            report['input_workers']=list(pool.map(input_worker,[(r,plan['checkpoint_path'],plan['expected_binding']) for r in range(4)]))
        assert len({r['PID'] for r in report['input_workers']})==4
        report['resources_after']=snapshot(root)
        assert report['resources_after']['disk_free_bytes'] > reserve
        assert all(hashlib.sha256(Path(r['original_path']).read_bytes()).hexdigest()==r['sha256'] for r in manifest['files'])
        report.update(input_runtime_admission_passed=True,real_replay_output_checks=0,
                      full_numerical_or_semantic_acceptance=False,restored_inputs_preserved=True)
        save();task.upload_artifact('input-runtime-admission',artifact_object=root/'report.json',wait_on_upload=True)
        print(json.dumps(dict(stage='input-runtime-admission',passed=True,scientific_acceptance=False)),flush=True)
        task.close()
    except BaseException as error:
        report.update(failed_stage=stage,error_type=type(error).__name__,error=str(error),failed_files_preserved=True)
        save();task.upload_artifact('input-runtime-failure',artifact_object=root/'report.json',wait_on_upload=True)
        raise


if __name__=='__main__':main()
