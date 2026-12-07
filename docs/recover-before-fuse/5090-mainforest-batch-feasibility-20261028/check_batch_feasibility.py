"""Single bounded synthetic feasibility control. No model or full replay."""
from pathlib import Path
import datetime,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,time,traceback,uuid
from clearml import Task
from clearml.backend_api.session import Session

def main():
 task=Task.init(reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 plan=json.loads(task.get_parameters()['General/plan']);s=Session();start=time.monotonic()
 root=Path('/clearml_agent_cache')/('rbf-5090-batch-feasibility-'+task.id);root.mkdir(exist_ok=False)
 report={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_id':task.id,'plan':plan,'scope':'synthetic_feasibility_only','original_real_sequence_verified':False,'full46_accepted':False,'GPU_runtime_usable':False,'all_batch_sizes_passed':False,'automatic_retry':False,'errors':[]}
 stage='physical_admission'
 try:
  worker=os.environ.get('CLEARML_WORKER_ID');assert worker==plan['worker']
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True);visible=set(raw.split());assert visible==set(plan['GPU_UUIDs'])
  active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True);assert not any(line.split(',')[0].strip() in visible for line in active.splitlines())
  response=s.send_request('workers','get_all',json={'last_seen':120});response.raise_for_status();rows=response.json()['data']['workers'];host=[]
  for w in rows:
   if not w['id'].startswith('10.100.34.130-5090:gpu'):continue
   owner=w.get('task');owner=owner.get('id') if isinstance(owner,dict) else owner
   devices={int(x) for x in w['id'].split(':gpu')[1].split(',')}
   if w['id']==worker:assert owner==task.id
   elif owner:assert not devices.intersection({4,5,6,7})
   host.append({'worker':w['id'],'task':owner})
  assert len(host)==3;report['worker_snapshot']=host
  stage='frozen_CUDA_runtime_qualification'
  import numpy as np,torch
  assert np.__version__=='1.26.4';report.update(numpy=np.__version__,torch=torch.__version__,torch_CUDA_build=torch.version.cuda,compiled_arch_flags=torch._C._cuda_getArchFlags(),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'))
  assert torch.cuda.is_available() and torch.cuda.device_count()==4
  report['devices']=[]
  for i in range(4):
   p=torch.cuda.get_device_properties(i)
   record={'logical_index':i,'name':p.name,'compute_capability':list(torch.cuda.get_device_capability(i)),'total_memory_bytes':p.total_memory,'UUID':str(p.uuid)};report['devices'].append(record)
   torch.cuda.set_device(i);x=torch.arange(16,dtype=torch.float64,device='cuda:'+str(i));y=(x*x+1).cpu().numpy();torch.cuda.synchronize(i);assert np.array_equal(y,np.arange(16,dtype=np.float64)**2+1);del x
  report['GPU_runtime_usable']=True
  stage='source_readback'
  import requests
  pub=Task.get_task(task_id=plan['registered_job_task']);assert str(pub.status)=='completed';a=pub.artifacts['paired-runtime-job'];assert a.hash==plan['job_sha256'] and a.size==plan['job_bytes']
  assert a.url.startswith('http://10.100.34.118:8081/')
  response=requests.get(a.url,headers=s.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,timeout=(20,120),allow_redirects=False);assert response.status_code==200;response.raw.decode_content=False;payload=response.raw.read();assert len(payload)==a.size and hashlib.sha256(payload).hexdigest()==a.hash
  with tarfile.open(fileobj=io.BytesIO(payload)) as ar:
   for name,spec in plan['source_files'].items():
    member=ar.getmember(name);assert member.isfile();b=ar.extractfile(member).read();assert len(b)==spec['bytes'] and hashlib.sha256(b).hexdigest()==spec['sha256'];(root/Path(name).name).write_bytes(b)
  def load(name,path):
   spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
  oracle=load('frozen_cpu_reference',root/'oracle.py');backend=load('independent_batched_history',root/'independent_batched_history.py');assert oracle.ATOL==oracle.RTOL==plan['ATOL']==plan['RTOL']==1e-8
  stage='synthetic_independent_reference'
  rng=np.random.default_rng(2027);histories=[]
  for i in range(plan['histories']):
   history=[]
   for j in range(plan['history_length']):
    a=rng.normal(scale=.02,size=(9,9));cov=a@a.T+np.eye(9)*(.2+.01*(j%7));mean=rng.normal(size=9);mean[6]=(-1 if j%2 else 1)*3.13
    history.append({'state_us':j*100000,'node':{'source_id':i%2,'node_id':str(i)+'-'+str(j)},'mean':mean.tolist(),'covariance':cov.tolist(),'score':float(.5+.4*rng.random())})
   histories.append(history)
  config={'process_noise':.05,'ci_weight':.4}
  begun=time.monotonic();reference=[oracle.fresh_history(h,config) for h in histories];report['CPU_reference_wall_seconds']=time.monotonic()-begun
  report['synthetic_input_sha256']=hashlib.sha256(json.dumps({'histories':histories,'config':config},sort_keys=True,separators=(',',':')).encode()).hexdigest()
  stage='batch_sweep';report['batch_results']=[];torch.cuda.set_device(0)
  for batch in plan['batch_sizes']:
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(0);torch.cuda.synchronize(0);begun=time.monotonic()
   got=backend.fresh_histories(histories,config,device='cuda:0',batch_size=batch);torch.cuda.synchronize(0);wall=time.monotonic()-begun;error=0.
   assert len(got)==len(reference)
   for x,y in zip(got,reference):
    assert set(x)==set(y)
    for k in x:
     if k in ('mean','covariance'):
      xx,yy=np.asarray(x[k]),np.asarray(y[k]);assert xx.shape==yy.shape and np.isfinite(xx).all() and np.isfinite(yy).all();assert np.allclose(xx,yy,atol=1e-8,rtol=1e-8);error=max(error,float(np.max(np.abs(xx-yy))))
     else:assert x[k]==y[k]
   row={'batch_size':batch,'wall_seconds':wall,'peak_allocated_bytes':torch.cuda.max_memory_allocated(0),'peak_reserved_bytes':torch.cuda.max_memory_reserved(0),'max_abs_error':error,'original_tolerance_passed':True,'histories':len(got)};report['batch_results'].append(row);print(json.dumps({'phase':'synthetic_batch_complete',**row}),flush=True)
  report['all_batch_sizes_passed']=True
 except BaseException as exc:report['errors'].append({'stage':stage,'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
 report.update(completed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_seconds=time.monotonic()-start)
 path=root/'batch-feasibility.json';path.write_text(json.dumps(report,indent=2)+'\n');assert task.upload_artifact('batch-feasibility',artifact_object=str(path),wait_on_upload=True,retries=0)
 print(json.dumps({'GPU_runtime_usable':report['GPU_runtime_usable'],'all_batch_sizes_passed':report['all_batch_sizes_passed'],'errors':report['errors'],'full46_accepted':False}),flush=True);task.close()
if __name__=='__main__':main()
