"""Approval-gated all-row CUDA forward candidate. No training or forest replay."""
import json,hashlib,os,sys,datetime,time
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def bound(root,relative):
 p=(root/relative).resolve();assert p.is_relative_to(root.resolve()) and p.is_file();return p

def main(spec):
 assert spec['approval_pending'] is False and spec['explicit_user_authority']
 os.environ.update(CUDA_VISIBLE_DEVICES=spec['gpu_uuid'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
 import subprocess,resource
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 assert subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()==spec['gpu_uuid']
 group=Path('/sys/fs/cgroup')/Path('/proc/self/cgroup').read_text().strip().split('::',1)[1].lstrip('/')
 assert {n:(group/n).read_text().strip() for n in ('memory.max','memory.swap.max','cpu.max')}=={'memory.max':'2147483648','memory.swap.max':'0','cpu.max':'100000 100000'}
 assert sorted(os.sched_getaffinity(0))==[0] and resource.getrlimit(resource.RLIMIT_AS)==(resource.RLIM_INFINITY,resource.RLIM_INFINITY)
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cuda312-torch241/site');sys.path.insert(0,str(Path(spec['stage_root'])/'inputs/source'))
 import torch
 from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
 from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
 from transvision.models.event_track_v2x.forest_training import batched_row_logits
 from transvision.models.event_track_v2x.forest_training_data import TrainingShard
 assert torch.__version__.split('+')[0]=='2.4.1' and torch.version.cuda=='12.1' and torch.cuda.device_count()==1
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.cuda.set_device(0)
 torch.cuda.set_per_process_memory_fraction(1073741824/torch.cuda.get_device_properties(0).total_memory,0)
 root=Path(spec['stage_root']);training=Path(spec['training_root']);data=root/'inputs/rows';manifest=data/'manifest.json';checkpoint=training/'final/checkpoint.json';assert sha(manifest)==spec['manifest_sha256'] and sha(checkpoint)==spec['checkpoint_sha256']
 inputs={str(manifest):sha(manifest),str(checkpoint):sha(checkpoint)}
 for relative,digest in spec['source_sha256'].items():
  p=bound(root/'inputs/source',relative);assert sha(p)==digest;inputs[str(p)]=digest
 scorer,ck=load_identity_checkpoint(checkpoint.parent,spec['checkpoint_sha256'],config=PaperForestTrackingConfig(),device='cuda:0');assert not scorer.model.training
 weight=bound(checkpoint.parent,ck['weights']['path']);assert sha(weight)==ck['weights']['sha256'];inputs[str(weight)]=sha(weight)
 m=json.loads(manifest.read_text());assert len(m['shards'])==32 and len({r['sequence_id'] for r in m['shards']})==32
 out=Path(spec['output']);assert out.parent==root and not out.exists();out.mkdir();plan=dict(spec,model_sha256=ck['model_sha256'],input_sha256=inputs,labels_used_for_row_selection=False,full_forest_replay=False)
 (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');records=[];done=0;started=time.monotonic()
 try:
  for record in m['shards']:
   path=bound(data,record['path']);assert sha(path)==record['sha256'];inputs[str(path)]=sha(path);shard=TrainingShard(path,record,parent_limit=ck['row_protocol']['parent_limit']);target=out/('sequence-'+record['sequence_id']+'.jsonl')
   with target.open('x') as stream,torch.no_grad():
    for start in range(0,record['nodes'],64):
     indices=range(start,min(start+64,record['nodes']));contexts=[shard.example(i)[0] for i in indices]
     values=batched_row_logits(scorer.model,contexts,max_nodes=ck['row_protocol']['parent_limit']+1,max_batch=64,geometry_weight=ck['geometry_weight'],process_noise=ck['row_protocol']['process_noise']);torch.cuda.synchronize()
     for i,context,value in zip(indices,contexts,values):
      stream.write(json.dumps({'sequence_id':record['sequence_id'],'row':i,'node_id':str(shard.arrays['node_id'][i]),'decision_us':context.decision_us,'context_indices':list(context.indices),'logits':value.cpu().double().tolist()},allow_nan=False)+'\n')
     # No embeddings or logits are cached here; raw objects are reconstructed from immutable arrays.
     del contexts,values
     shard._observations.clear()
     done+=len(indices)
   records.append({'sequence_id':record['sequence_id'],'rows':record['nodes'],'path':target.name,'sha256':sha(target),'source_shard_sha256':record['sha256']});print(json.dumps({'stage':'full_real_row_CUDA_forward','seed':spec['seed'],'completed_rows':done,'total_rows':sum(r['nodes'] for r in m['shards'])}),flush=True);del shard
  assert done==spec['expected_rows'] and all(sha(p)==h for p,h in inputs.items())
  receipt={'status':'full_row_CUDA_forward_completed','seed':spec['seed'],'rows':done,'sequences':records,'input_sha256':inputs,'model_sha256':ck['model_sha256'],'checkpoint_sha256':spec['checkpoint_sha256'],'GPU_uuid':spec['gpu_uuid'],'elapsed_seconds':time.monotonic()-started,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'peak_GPU_tensor_bytes':torch.cuda.max_memory_allocated(),'independent_numeric_accepted':False,'forest_replay_executed':False};(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 except BaseException as e:
  (out/'failure.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e),'completed_rows':done,'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main(json.load(sys.stdin))
