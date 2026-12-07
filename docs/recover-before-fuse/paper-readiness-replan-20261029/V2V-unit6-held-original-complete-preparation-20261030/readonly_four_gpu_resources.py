from clearml import Task
import os,json,subprocess,pathlib,shutil,tempfile,datetime
p=pathlib.Path(tempfile.mkdtemp(prefix="rbf-v2v-resource-readonly-"))
t=Task.init()
def run(args):
 r=subprocess.run(args,text=True,capture_output=True,timeout=20);return dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
r={"at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"worker":os.environ.get("CLEARML_WORKER_ID"),"CPU_affinity":sorted(os.sched_getaffinity(0)),"memory":{x.split(":")[0]:int(x.split()[1])*1024 for x in pathlib.Path("/proc/meminfo").read_text().splitlines() if x.startswith(("MemTotal:","MemAvailable:","SwapTotal:","SwapFree:"))},"disk":dict(zip(("total","used","free"),shutil.disk_usage(p))),"gpu":run(["nvidia-smi","--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu","--format=csv,noheader,nounits"]),"compute_processes":run(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"]),"model_executed":False,"GPU_initialized":False,"teacher_modified":False}
r['effective_cgroup']={}
for name in ('memory.max','memory.current','memory.peak','memory.events','memory.swap.max','cpu.max','cpuset.cpus.effective','pids.max'):
 path=pathlib.Path('/sys/fs/cgroup')/name
 try:r['effective_cgroup'][name]=path.read_text().strip()
 except OSError:r['effective_cgroup'][name]=None
r['GPU_index_map']=run(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'])
r['new_resource_caps_added']=False
f=p/"resource.json";f.write_text(json.dumps(r,indent=2));t.upload_artifact("resource-readonly",artifact_object=str(f),wait_on_upload=True);print(json.dumps(r),flush=True)
