"""Read-only 3090 CPU-control admission. No model, numeric oracle, or GPU compute."""
from pathlib import Path
import csv,datetime,hashlib,json,os,platform,shutil,subprocess,sys,tempfile,traceback
WORKERS=('10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7')
EIGHT='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
def checked_physical_map(observed,by_minor,requested):
 visible={r['uuid'] for r in observed}
 assert len(observed)==len(visible)==4
 assert set(by_minor)==set(range(8)) and len(set(by_minor.values()))==8
 by_uuid={uuid:minor for minor,uuid in by_minor.items()}
 assert visible<=set(by_uuid)
 selected_minors={by_uuid[uuid] for uuid in visible}
 assert selected_minors==requested, 'visible UUIDs do not belong to requested host device-minor partition'
 mapping={WORKERS[0]:sorted(by_minor[i] for i in range(4)),WORKERS[1]:sorted(by_minor[i] for i in range(4,8)),EIGHT:sorted(by_minor.values())}
 assert not (set(mapping[WORKERS[0]])&set(mapping[WORKERS[1]]))
 return mapping,selected_minors

def main():
 assert not sys.flags.optimize and sys.platform=='linux' and platform.machine()=='x86_64'
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher cache control 3090 readonly admission',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 out=Path(tempfile.mkdtemp(prefix='teacher-cache-3090-admission-'))/'resource-admission.json'
 report={'at':datetime.datetime.now().astimezone().isoformat(),'purpose':'teacher_witness_payload_cache_control','probe_task_id':task.id,'probe_source_sha256':hashlib.sha256(task.data.script.diff.encode()).hexdigest(),'resource_admission_passed':False,'numeric_execution':False,'GPU_compute_performed':False,'other_tasks_modified':False}
 error=None
 try:
  worker=os.environ['CLEARML_WORKER_ID'];assert worker in WORKERS;report['worker']=worker
  command=lambda args:subprocess.check_output(args,text=True,timeout=30)
  raw=command(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'])
  observed=[{'index':int(row[0].strip()),'uuid':row[1].strip(),'model':row[2].strip()} for row in csv.reader(raw.splitlines())]
  report['visible_GPUs']=observed;visible={r['uuid'] for r in observed};indices={r['index'] for r in observed}
  requested={int(x) for x in worker.split(':gpu')[1].split(',')};assert len(visible)==4
  report['container_local_indices']=sorted(indices)
  assert all('3090' in r['model'] for r in observed)
  by_minor={};sources=[]
  for file in Path('/proc/driver/nvidia/gpus').glob('*/information'):
   text=file.read_text();fields={line.partition(':')[0].strip():line.partition(':')[2].strip() for line in text.splitlines() if ':' in line}
   if 'GPU UUID' in fields and 'Device Minor' in fields:
    minor=int(fields['Device Minor']);assert minor not in by_minor;by_minor[minor]=fields['GPU UUID'];sources.append({'path':str(file),'sha256':hashlib.sha256(text.encode()).hexdigest(),'minor':minor,'uuid':fields['GPU UUID']})
  report['physical_mapping_sources']=sources
  mapping,selected_minors=checked_physical_map(observed,by_minor,requested)
  report.update(worker_UUID_map=mapping,selected_host_device_minors=sorted(selected_minors),physical_mapping_basis='GPU UUID plus host driver Device Minor, not container-local nvidia-smi index')
  active=set(command(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).split());report['visible_compute_process_UUIDs']=sorted(active&visible);assert not (active&visible)
  rows=Session().send_request('workers','get_all',json={}).json()['data']['workers'];snap=[];own=False
  for row in rows:
   ident=row['id'];owner=row.get('task');tid=owner.get('id') if isinstance(owner,dict) else owner
   if not ident.startswith('10.100.34.27-3090:'):continue
   snap.append({'worker':ident,'task_id':tid})
   if ident==worker:assert tid==task.id;own=True
   if tid and tid!=task.id:assert ident in mapping and not (set(mapping[ident])&visible)
  assert own;report['active_worker_snapshot']=snap
  os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
  import numpy
  report.update(numpy=numpy.__version__,Python=sys.version,CPU_affinity=sorted(os.sched_getaffinity(0)),CUDA_disabled=True)
  assert numpy.__version__=='1.26.4'
  available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
  base=Path('/clearml_agent_cache');report.update(available_RAM_bytes=available,work_base=str(base),work_base_exists=base.is_dir())
  assert base.is_dir() and os.access(base,os.W_OK);report.update(work_free_bytes=shutil.disk_usage(base).free,work_on_separate_mount=base.stat().st_dev!=Path('/').stat().st_dev)
  assert available>=2*1024**3 and report['work_on_separate_mount'] and report['work_free_bytes']>=1024**3
  report.update(resource_admission_passed=True,independently_verified_physical_UUID_map=True,physical_GPU_nonoverlap_verified=True)
 except BaseException as e:
  error=e;report.update(error_type=type(e).__name__,error_message=str(e),traceback=traceback.format_exc(),automatic_retry=False)
 out.write_text(json.dumps(report,indent=2)+'\n');task.upload_artifact('resource-admission',artifact_object=str(out),wait_on_upload=True)
 print(json.dumps({'resource_admission_passed':report['resource_admission_passed'],'worker':report.get('worker'),'numeric_execution':False}),flush=True)
 if error:raise error
if __name__=='__main__':main()
