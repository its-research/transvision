import os,sys,json,resource,signal,hashlib,datetime
from pathlib import Path
root=Path('/home/lbin/rbf-independent-native-20261011/seed1337-input-1fbc7d3cef6f')
os.environ.update(CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});resource.setrlimit(resource.RLIMIT_AS,(2147483648,2147483648));signal.alarm(60)
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=1337,host='10.100.35.112',CPU_affinity=sorted(os.sched_getaffinity(0)),address_space_limit_bytes=2147483648,CUDA_disabled=True,actual_model_load_passed=False,full_replay_accepted=False)
try:
 sys.path.insert(0,str(root/'inputs/source'))
 sys.path.insert(0,str(Path.home()/'rbf-independent-native-20261011/cpu-torch241-relay/site'))
 import torch
 from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
 from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
 folder=root/'checkpoint-166327b707434299bc0b09e09cb93b6f/training/final';digest='555933fe561286b8cfeeda138f55aa49cdd19f718ea1783c2ed7700497f8c18b'
 assert hashlib.sha256((folder/'checkpoint.json').read_bytes()).hexdigest()==digest
 scorer,manifest=load_identity_checkpoint(folder,digest,config=PaperForestTrackingConfig(),device='cpu')
 result.update(actual_model_load_passed=True,torch_version=torch.__version__,model_sha256=manifest['model_sha256'],checkpoint_sha256=digest,device=str(next(scorer.model.parameters()).device),training=scorer.model.training)
except BaseException as e:result.update(error_type=type(e).__name__,error=str(e))
result['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps(result))
