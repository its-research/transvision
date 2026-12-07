"""One read-only four-A100 resource observation; no numerical workload."""
from pathlib import Path
import datetime,hashlib,importlib.metadata,json,os,platform,shutil,subprocess,tempfile
import xml.etree.ElementTree as ET
from clearml import Task
HOST="10.100.34.18-A100"
WORKERS={HOST+":gpu0,1,2,3":{0,1,2,3},HOST+":gpu4,5,6,7":{4,5,6,7}}
DEST="http://10.100.34.118:8081"
def command(args):
 p=subprocess.run(args,capture_output=True,text=True,timeout=30)
 assert p.returncode==0,(args[0],p.stderr[-1000:])
 return p.stdout

def gpu_gate(worker,rows,processes):
 assert worker in WORKERS
 assert len(rows)==4 and len({r["uuid"] for r in rows})==4
 assert {r["minor"] for r in rows}==WORKERS[worker]
 assert all(r["uuid"].startswith("GPU-") and "A100" in r["name"] for r in rows)
 visible={r["uuid"] for r in rows}
 assert not [r for r in processes if r["uuid"] in visible],"occupied selected physical GPUs"
 return True

def read(p):
 try:return Path(p).read_text().strip()
 except OSError as e:return {"unavailable":type(e).__name__}

def main():
 task=Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics",task_name="teacher1337 four A100 read-only route admission once",reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=DEST)
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,worker=os.environ.get("CLEARML_WORKER_ID"),source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numerical_execution=False,model_or_database_read=False,resource_caps_added=False,CUDA_disabled_by_probe=False,existing_tasks_modified=False,full_teacher_input_or_storage_capacity_admitted=False)
 error=None
 try:
  root=ET.fromstring(command(["nvidia-smi","-q","-x"]))
  rows=[dict(uuid=g.findtext("uuid"),minor=int(g.findtext("minor_number")),name=g.findtext("product_name"),total_memory=g.findtext("fb_memory_usage/total"),used_memory=g.findtext("fb_memory_usage/used")) for g in root.findall("gpu")]
  text=command(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"])
  processes=[]
  for line in text.splitlines():
   if line.strip():
    a=[v.strip() for v in line.split(",")];assert len(a)==3
    processes.append(dict(uuid=a[0],pid=int(a[1]),used_memory=a[2]))
  report.update(gpus=rows,compute_processes=processes)
  report["physical_four_card_group_idle_at_observation"]=gpu_gate(report["worker"],rows,processes)
  report["CPU"]=dict(logical_count=os.cpu_count(),affinity_observed=sorted(os.sched_getaffinity(0)),load_average=list(os.getloadavg()),cgroup={p:read(p) for p in ["/proc/self/cgroup","/sys/fs/cgroup/cpu.max","/sys/fs/cgroup/cpuset.cpus.effective","/sys/fs/cgroup/cpu/cpu.cfs_quota_us","/sys/fs/cgroup/cpu/cpu.cfs_period_us"]})
  report["memory"]=dict(meminfo=read("/proc/meminfo"),pressure=read("/proc/pressure/memory"),cgroup={p:read(p) for p in ["/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current","/sys/fs/cgroup/memory.swap.max","/sys/fs/cgroup/memory.events"]})
  mounts=[]
  for line in Path("/proc/self/mountinfo").read_text().splitlines():
   a,b=line.split(" - ",1);left=a.split();right=b.split();mounts.append(dict(mountpoint=left[4].replace("\\040"," "),filesystem=right[0],options=left[5]))
  disks=[]
  for p in [Path("/"),Path("/tmp"),Path("/clearml_agent_cache")]:
   if not p.exists():continue
   resolved=p.resolve();matches=[m for m in mounts if resolved==Path(m["mountpoint"]) or resolved.is_relative_to(m["mountpoint"])]
   mount=max(matches,key=lambda m:len(Path(m["mountpoint"]).parts));u=shutil.disk_usage(p)
   disks.append(dict(path=str(p),resolved=str(resolved),device=p.stat().st_dev,free_bytes=u.free,total_bytes=u.total,writable_access_observed=os.access(p,os.W_OK),mount=mount,native_disk_candidate=mount["filesystem"] in ["ext4","xfs","btrfs"]))
  report["filesystems"]=disks
  versions={}
  for n in ["numpy","scipy","torch","clearml"]:
   try:versions[n]=importlib.metadata.version(n)
   except importlib.metadata.PackageNotFoundError:versions[n]=None
  report["runtime"]=dict(python=platform.python_version(),machine=platform.machine(),packages=versions)
  report["observation_complete"]=True
 except BaseException as e:
  error=e;report.update(observation_complete=False,error_type=type(e).__name__,error=str(e))
 with tempfile.TemporaryDirectory(prefix="teacher1337-resource-report-") as tmp:
  p=Path(tmp)/"resource.json";p.write_text(json.dumps(report,indent=2)+"\n")
  assert task.upload_artifact("resource",artifact_object=str(p),wait_on_upload=True)
 print(json.dumps(report),flush=True)
 if error is not None:raise error
 task.close()
if __name__=="__main__":main()
