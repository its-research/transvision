"""Approval-gated largest-shard admission; CUDA disabled, no neural forward."""
import os,sys,json,hashlib,resource,time,signal
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main(s):
 assert s['approval_pending'] is False and s['explicit_user_authority']
 signal.alarm(900)
 os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 g=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
 assert (g/'memory.max').read_text().strip()=='2147483648' and (g/'memory.swap.max').read_text().strip()=='0' and (g/'cpu.max').read_text().strip()=='100000 100000' and sorted(os.sched_getaffinity(0))==[0]
 root=Path(s['stage_root']);source=root/'inputs/source';data=root/'inputs/rows'
 for p,h in s['source_sha256'].items():assert sha(source/p)==h
 assert sha(data/'manifest.json')==s['manifest_sha256']
 manifest=json.loads((data/'manifest.json').read_text());assert len(manifest['shards'])==32
 record=max(manifest['shards'],key=lambda r:r['nodes'])
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cuda312-torch241/site');sys.path.insert(0,str(source))
 from transvision.models.event_track_v2x.forest_training_data import TrainingShard
 import torch
 assert not torch.cuda.is_initialized() and not torch.cuda.is_available()
 shard=TrainingShard(data/record['path'],record,parent_limit=8);started=time.monotonic()
 # Same full-row access pattern and overlapping-context cache as CUDA producer.
 for start in range(0,record['nodes'],64):
  contexts=[shard.example(i)[0] for i in range(start,min(start+64,record['nodes']))]
  del contexts
  shard._observations.clear()
 assert not torch.cuda.is_initialized()
 assert all(sha(source/p)==h for p,h in s['source_sha256'].items()) and sha(data/'manifest.json')==s['manifest_sha256']
 print(json.dumps(dict(seed=s['seed'],sequence_id=record['sequence_id'],rows=record['nodes'],peak_process_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cgroup_memory_peak=(g/'memory.peak').read_text().strip(),elapsed_seconds=time.monotonic()-started,CUDA_initialized=False,neural_forward_executed=False,full_row_numeric_accepted=False,largest_node_count_only=True,batch_observation_cache_released=True,full_GPU_memory_admission=False)),flush=True)
if __name__=='__main__':main(json.load(sys.stdin))
