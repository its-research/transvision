"""Combined full real-event validation, isolated from formal restart and live parity jobs."""
import hashlib,json,os,pathlib,resource,subprocess,sys,time,zipfile
import requests
from clearml import Task
from clearml.backend_api.session import Session

SHA='9d82f4a5c7e4900375ccb01c426db02353b937536b1a65cff5b8b61b92fcd962'
URL='http://10.100.34.118:8081/rbf-validation/combined-real-20261019/'+SHA+'.zip'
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
    assert size==39537624 and h.hexdigest()==SHA
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            p=pathlib.PurePosixPath(member.filename)
            assert not p.is_absolute() and '..' not in p.parts
            assert (member.external_attr >> 16) & 0o170000 != 0o120000
        z.extractall(root)
    for name,digest in json.loads((root/'source-pins.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    print(json.dumps({'phase':'all_input_bytes_verified','sha256':SHA,'bytes':size}),flush=True)
    gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    rows=[tuple(x.strip() for x in line.split(',')) for line in gpu.stdout.splitlines()]
    expected={'GPU-4c2f5864-985f-a768-63f4-8e018a8722fb','GPU-decfb0b5-3433-6a46-d51f-e3e295928133','GPU-fb345e2e-e231-9037-fbd3-ba0218db9997','GPU-fca4bf43-c561-4454-5a83-74680cf58784'}
    assert len(rows)==4 and {row[0] for row in rows}==expected
    processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    assert not processes.stdout.strip(), 'physical GPUs have compute processes; preserve outputs and fail before replay'
    admission={'GPU_UUIDs':sorted(expected),'GPU_memory_used_MiB':dict(rows),'compute_processes':processes.stdout,'CPU_RAM_caps_added':False,'performance_isolation_verified':False}
    (out/'resource-admission.json').write_text(json.dumps(admission))
    print(json.dumps({'phase':'task_local_physical_GPU_verified','admission':admission}),flush=True)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['TMPDIR']=str(out)
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread',str(root/'restricted_children.cpp'),'-o',str(out/'native.so')],check=True)
    subprocess.run([sys.executable,'-u',str(root/'paired_combined_real_replay.py')],cwd=root,check=True)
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
