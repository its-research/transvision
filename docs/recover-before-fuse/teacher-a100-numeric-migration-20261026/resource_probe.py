import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json,datetime,shutil,tempfile,subprocess,platform
from clearml import Task

def main():
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher full46 A100 CPU numeric resource admission',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 worker=os.environ.get('CLEARML_WORKER_ID')
 assert worker in ('10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7')
 def command(args):
  p=subprocess.run(args,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr;return p.stdout
 gpu=command(['nvidia-smi','--query-gpu=index,uuid,name,memory.total','--format=csv,noheader,nounits'])
 processes=command(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'])
 visible={line.split(',')[1].strip() for line in gpu.splitlines() if line.strip()};assert len(visible)==4
 active=[line for line in processes.splitlines() if line.split(',')[0].strip() in visible];assert not active,active
 import numpy
 rows=[]
 for name in ('/','/tmp','/clearml_agent_cache'):
  p=Path(name)
  if p.exists():
   usage=shutil.disk_usage(p);rows.append(dict(path=name,resolved=str(p.resolve()),device=p.stat().st_dev,free_bytes=usage.free,total_bytes=usage.total,writable=os.access(p,os.W_OK)))
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),worker=worker,gpus=gpu,active_visible_GPU_processes=active,CPU_affinity=sorted(os.sched_getaffinity(0)),memory=[l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith(('MemAvailable:','SwapFree:'))],filesystems=rows,python=platform.python_version(),numpy=numpy.__version__,CUDA_disabled=True,numerical_execution=False,cleanup=False)
 with tempfile.TemporaryDirectory(prefix='teacher-admission-report-') as d:
  path=Path(d)/'resource.json';path.write_text(json.dumps(report,indent=2)+'\n');task.upload_artifact('resource',artifact_object=str(path),wait_on_upload=True)
 print(json.dumps(report),flush=True);task.close()
if __name__=='__main__':main()
