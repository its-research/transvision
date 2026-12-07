"""Combined full real-event validation, isolated from formal restart and live parity jobs."""
import hashlib,json,os,pathlib,resource,subprocess,sys,time,zipfile
import requests
from clearml import Task
from clearml.backend_api.session import Session

SHA='3e2c8cabe3fa39b3c0c9686698b93b808d5417da2e4467d60af6978f115a32b0'
URL='http://10.100.34.118:8081/rbf-validation/reference-112-v2-20261020/'+SHA+'.zip'
task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
               task_name='seed2027 combined optimization full real parity',
               auto_connect_frameworks=False,auto_connect_arg_parser=False,
               reuse_last_task_id=False)
task.output_uri='http://10.100.34.118:8081'
root=pathlib.Path('/job');root.mkdir(exist_ok=False)
out=pathlib.Path('/output');out.mkdir(exist_ok=False)
started=time.monotonic()
print(json.dumps({'phase':'resources','affinity':sorted(os.sched_getaffinity(0)),
                  'cgroup':{n:pathlib.Path('/sys/fs/cgroup',n).read_text().strip()
                            for n in ['cpu.max','memory.max','memory.swap.max']}}),flush=True)
try:
    archive=root/'inputs.zip';h=hashlib.sha256();size=0
    with requests.get(URL,headers=Session().add_auth_headers({}),stream=True,allow_redirects=False,timeout=(30,60)) as response,archive.open('xb') as f:
        assert response.status_code==200
        for chunk in response.iter_content(1048576):
            f.write(chunk);h.update(chunk);size+=len(chunk)
    assert size==39546563 and h.hexdigest()==SHA
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            p=pathlib.PurePosixPath(member.filename)
            assert not p.is_absolute() and '..' not in p.parts
            assert (member.external_attr >> 16) & 0o170000 != 0o120000
        z.extractall(root)
    for name,digest in json.loads((root/'source-pins.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    print(json.dumps({'phase':'all_input_bytes_verified','sha256':SHA,'bytes':size}),flush=True)
    reference=root/'reference452.jsonl.gz';h=hashlib.sha256();n=0
    with requests.get('http://10.100.34.118:8081/rbf-validation/reference-112-v2-20261020/42ffd8a2bc8ef5134ae8d5bae3b7665e7d05912797f71466160998354d55a9c0.jsonl.gz',headers=Session().add_auth_headers({}),stream=True,allow_redirects=False,timeout=(30,60)) as response,reference.open('xb') as f:
        assert response.status_code==200
        for chunk in response.iter_content(1048576):f.write(chunk);h.update(chunk);n+=len(chunk)
    assert n==174531412 and h.hexdigest()=='42ffd8a2bc8ef5134ae8d5bae3b7665e7d05912797f71466160998354d55a9c0'
    print(json.dumps({'phase':'112_reference_bytes_verified','bytes':n,'sha256':h.hexdigest()}),flush=True)
    gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    rows=[tuple(x.strip() for x in line.split(',')) for line in gpu.stdout.splitlines()]
    expected={row[0] for row in rows}
    assert len(rows)==4 and len(expected)==4
    names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).splitlines()
    assert len(names)==4 and all('A100' in name for name in names)
    assert len(os.sched_getaffinity(0))>=8
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    assert not processes.stdout.strip(), 'physical GPUs have compute processes; preserve outputs and fail before replay'
    admission={'GPU_UUIDs':sorted(expected),'GPU_memory_used_MiB':dict(rows),'compute_processes':processes.stdout,'CPU_RAM_caps_added':False,'performance_isolation_verified':False}
    (out/'resource-admission.json').write_text(json.dumps(admission))
    print(json.dumps({'phase':'task_local_physical_GPU_verified','admission':admission}),flush=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    os.environ['TMPDIR']=str(out)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread',str(root/'restricted_children.cpp'),'-o',str(out/'native.so')],check=True)
    with (out/'native-equivalence.json').open('w') as controls:
        subprocess.run([sys.executable,str(root/'test_prepared_native_equivalence_v2.py')],cwd=root,stdout=controls,check=True)
    print(json.dumps({'phase':'native_1_4_8_controls_passed'}),flush=True)
    subprocess.run([sys.executable,'-u',str(root/'reference_112_replay.py')],cwd=root,check=True)
except BaseException as exc:
    (out/'bootstrap-failure.json').write_text(json.dumps({'type':type(exc).__name__,'message':str(exc)}))
    raise
finally:
    usage={'elapsed_seconds':time.monotonic()-started,
           'child_maxrss_KiB':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
    (out/'resource-usage.json').write_text(json.dumps(usage))
    # Child has exited before uploading SQLite, including retained failed output.
    for p in sorted(out.iterdir()):
        if p.is_file():
            task.upload_artifact(name=p.name,artifact_object=p,wait_on_upload=True)
    print(json.dumps({'phase':'outputs_uploaded','resource_usage':usage}),flush=True)
