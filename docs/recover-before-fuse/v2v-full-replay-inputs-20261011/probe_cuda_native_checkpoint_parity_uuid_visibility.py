"""Approval-gated bounded CUDA/CPU parity probe; synthetic causal inputs, no replay."""
import os,sys,json,hashlib,signal,resource,datetime,subprocess
from pathlib import Path

def main():
 signal.alarm(120)
 os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 spec=json.load(sys.stdin)
 assert spec['approval_pending'] is False and spec['explicit_user_authority']
 os.environ['CUDA_VISIBLE_DEVICES']=spec['gpu_uuid']
 group=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
 limits={n:(group/n).read_text().strip() for n in ('memory.max','memory.swap.max','cpu.max')}
 assert limits=={'memory.max':'2147483648','memory.swap.max':'0','cpu.max':'100000 100000'} and sorted(os.sched_getaffinity(0))==[0]
 assert resource.getrlimit(resource.RLIMIT_AS)==(resource.RLIM_INFINITY,resource.RLIM_INFINITY)
 processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip();assert not processes,'GPU already occupied'
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();assert gpu==spec['gpu_uuid']
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cuda312-torch241/site')
 sys.path.insert(0,str(Path(spec['checkpoints'][0]['path']).parents[3]/'inputs/source'))
 import torch
 from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
 from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
 from transvision.models.event_track_v2x.learned_identity import CausalIdentityInput
 assert torch.__version__.split('+')[0]=='2.4.1' and torch.version.cuda=='12.1'
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==spec['gpu_uuid']
 torch.cuda.set_device(0);props=torch.cuda.get_device_properties(0)
 torch.cuda.set_per_process_memory_fraction(spec['GPU_allocator_limit_bytes']/props.total_memory,0)
 results=[]
 for item in spec['checkpoints']:
  folder=Path(item['path']).parent;assert hashlib.sha256((folder/'checkpoint.json').read_bytes()).hexdigest()==item['expected']
  cpu,m=load_identity_checkpoint(folder,item['expected'],config=PaperForestTrackingConfig(),device='cpu')
  cuda,mc=load_identity_checkpoint(folder,item['expected'],config=PaperForestTrackingConfig(),device='cuda:0');assert m['model_sha256']==mc['model_sha256'] and not cpu.model.training and not cuda.model.training
  generator=torch.Generator().manual_seed(1337);cases=[]
  for n,r,h in ((1,1,0),(2,3,4),(0,3,2),(4,0,2)):
   batch=dict(left=torch.randn(n,203,generator=generator),right=torch.randn(r,203,generator=generator),history=torch.randn(h,203,generator=generator),history_source=torch.arange(h,dtype=torch.int64)%2,decision_us=1000000)
   for name,count in (('left',n),('right',r),('history',h)):
    batch[name+'_information_us']=torch.full((count,),100000,dtype=torch.int64);batch[name+'_arrival_us']=torch.full((count,),200000,dtype=torch.int64)
   with torch.no_grad():
    a=cpu.model(CausalIdentityInput(**batch));b=cuda.model(CausalIdentityInput(**{k:v.to('cuda:0') if isinstance(v,torch.Tensor) else v for k,v in batch.items()}));torch.cuda.synchronize()
   maximum=0.
   for name,x in vars(a).items():
    y=getattr(b,name).cpu();assert x.shape==y.shape and torch.isfinite(y).all() and torch.allclose(x,y,atol=1e-4,rtol=1e-4),name
    if x.numel():maximum=max(maximum,float((x-y).abs().max()))
   cases.append({'shape':[n,r,h],'max_abs_error':maximum})
  results.append({'seed':item['seed'],'checkpoint_sha256':item['expected'],'model_sha256':m['model_sha256'],'cases':cases})
  del cpu,cuda;torch.cuda.empty_cache()
 print(json.dumps({'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed':True,'limits':limits,'gpu_uuid':gpu,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_GPU_tensor_bytes':torch.cuda.max_memory_allocated(),'results':results,'synthetic_inputs_only':True,'full_row_CUDA_parity_accepted':False,'full_replay_executed':False}),flush=True)
if __name__=='__main__':main()
