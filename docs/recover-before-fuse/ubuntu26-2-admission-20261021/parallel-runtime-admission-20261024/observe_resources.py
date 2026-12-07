"""Read-only ubuntu26-2 worker observation; no tensors, replay, installation or cleanup."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import datetime,json,platform,shutil,subprocess,sys
from pathlib import Path
from clearml import Task
WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
PLAN='user-authorized V2V entry and SparseCoop eight-card qualification'
assert os.environ.get('CLEARML_WORKER_ID')==WORKER

def read(p):
 try:return Path(p).read_text()
 except OSError as e:return {'unavailable':type(e).__name__}

def cmd(a):
 r=subprocess.run(a,capture_output=True,text=True,timeout=30)
 return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)

t=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='ubuntu26-2 CUDA-visible resource admission 20261024',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),task_id=t.id,worker=WORKER,qualification_plan_sha256=PLAN,python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),affinity=sorted(os.sched_getaffinity(0)),GPU=cmd(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,compute_cap','--format=csv,noheader,nounits']),compute_processes=cmd(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits']),files={p:read(p) for p in ['/proc/meminfo','/proc/pressure/cpu','/proc/pressure/memory','/proc/pressure/io','/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.current','/sys/fs/cgroup/memory.swap.current','/etc/os-release']},disk={p:dict(zip(['total','used','free'],shutil.disk_usage(p))) for p in ['/opt','/tmp']},replay_executed=False,tensor_workload_executed=False,teacher_modified=False,resource_caps_added=False,resource_admitted=False)
import torch
report['torch']=dict(version=str(torch.__version__),CUDA_runtime=torch.version.cuda,build=torch.__config__.show())
report['torch'].update(native_architectures=torch.cuda.get_arch_list(), cuda_available=torch.cuda.is_available(), devices=[dict(index=i, name=torch.cuda.get_device_name(i), uuid=str(getattr(torch.cuda.get_device_properties(i),'uuid','unknown')), capability=list(torch.cuda.get_device_capability(i)), total_memory=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())])
report['checked_at_end']=datetime.datetime.now(datetime.timezone.utc).isoformat()
p=Path('full5979-resource-observation.json');assert not p.exists();p.write_text(json.dumps(report,indent=2)+'\n')
t.upload_artifact('resource-observation',artifact_object=p,wait_on_upload=True)
print(json.dumps(report),flush=True);t.close()
