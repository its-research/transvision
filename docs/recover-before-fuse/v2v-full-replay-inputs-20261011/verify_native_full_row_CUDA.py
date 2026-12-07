"""Independent all-real-row CUDA audit; unchanged float64 reference, no Torch."""
import hashlib,importlib.util,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def module(name,path,digest):
 if sha(path)!=digest:raise ValueError('verifier/reference source identity differs')
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def validate_input_support(actual,expected,pins):
 if actual!=expected:raise ValueError('exact CUDA input support differs')
 for path,digest in actual.items():
  if path in pins and pins[path]!=digest:raise ValueError('CUDA input conflicts with independent provenance')

def verify(spec):
 if spec['ready_to_execute'] is not True:raise ValueError('complete producer readback required')
 if 'torch' in sys.modules:raise ValueError('independent verifier must not import Torch')
 base=module('pinned_native_provenance',spec['provenance_source'],spec['provenance_sha256'])
 ref=module('unchanged_float64',spec['reference'],base.REFERENCE_SHA)
 pins={spec['provenance_source']:spec['provenance_sha256'],spec['reference']:base.REFERENCE_SHA}
 args=SimpleNamespace(**spec['provenance_args'])
 data,training,manifest,original,ck,weights=base.provenance(args,ref,pins)
 root=Path(spec['CUDA_output']).absolute()
 receipt=base.read(base.contained(root,'receipt.json'),spec['CUDA_receipt_sha256'],pins)
 plan=base.read(base.contained(root,'plan.json'),spec['CUDA_plan_sha256'],pins)
 if (receipt['status']!='full_row_CUDA_forward_completed' or receipt['seed']!=args.seed
     or receipt['checkpoint_sha256']!=original['checkpoint_sha256'] or receipt['model_sha256']!=ck['model_sha256']
     or receipt['GPU_uuid']!=spec['GPU_uuid'] or receipt['forest_replay_executed'] is not False
     or plan['labels_used_for_row_selection'] is not False or plan['full_forest_replay'] is not False
     or plan['checkpoint_sha256']!=original['checkpoint_sha256'] or plan['manifest_sha256']!=args.manifest_sha256):
  raise ValueError('CUDA producer scope or model differs')
 if plan['seed']!=args.seed or plan['model_sha256']!=ck['model_sha256'] or plan['gpu_uuid']!=spec['GPU_uuid']:
  raise ValueError('CUDA plan identity differs')
 expected={str(data/'manifest.json'):args.manifest_sha256,str(training/'final/checkpoint.json'):original['checkpoint_sha256'],str(training/'final'/ck['weights']['path']):ck['weights']['sha256']}
 expected.update({str(data/r['path']):r['sha256'] for r in manifest['shards']})
 if plan['source_sha256']!=spec['expected_source_sha256']:raise ValueError('approved source support differs')
 expected.update({str(Path(args.source_root)/n):h for n,h in spec['expected_source_sha256'].items()})
 validate_input_support(receipt['input_sha256'],expected,pins)
 for path,digest in receipt['input_sha256'].items():
  if path in pins and pins[path]!=digest:raise ValueError('CUDA input conflicts with independent provenance')
  if sha(path)!=digest:raise ValueError('CUDA actual input bytes differ')
  pins[path]=digest
 records=manifest['shards'];proofs=receipt['sequences']
 if len(proofs)!=32 or [p['sequence_id'] for p in proofs]!=[r['sequence_id'] for r in records]:raise ValueError('complete ordered 32 sequence scope required')
 out=Path(spec['output']).absolute()
 if out.exists() or any(p.is_symlink() for p in (out,*out.parents)):raise ValueError('fresh ordinary output required')
 out.mkdir(parents=True);done=failed=0;maximum=0.;results=[]
 try:
  with (out/'failed-rows.jsonl').open('x') as errors:
   for record,proof in zip(records,proofs):
    path=base.contained(root,proof['path'])
    if proof['rows']!=record['nodes'] or proof['source_shard_sha256']!=record['sha256'] or sha(path)!=proof['sha256']:raise ValueError('full sequence bytes/coverage differs')
    pins[str(path)]=proof['sha256']
    with np.load(base.contained(data,record['path']),allow_pickle=False) as payload:
     a={k:payload[k] for k in ('features','source','information_us','arrival_us','mean','covariance','state_us','lengths','contexts','decision_us','node_id')}
    scene_failed=0;scene_max=0.
    with path.open() as stream:
     for start in range(0,record['nodes'],64):
      indices=np.arange(start,min(start+64,record['nodes']),dtype=np.int64)
      for i,v in zip(indices,ref.reference(weights,a,indices)):
       row=json.loads(next(stream));length=int(a['lengths'][i])
       if (set(row)!=set(('sequence_id','row','node_id','decision_us','context_indices','logits')) or type(row['row']) is not int
           or row['row']!=int(i) or row['sequence_id']!=record['sequence_id'] or row['node_id']!=str(a['node_id'][i])
           or type(row['decision_us']) is not int or row['decision_us']!=int(a['decision_us'][i])
           or not isinstance(row['context_indices'],list) or any(type(j) is not int for j in row['context_indices']) or row['context_indices']!=a['contexts'][i,:length].tolist()):raise ValueError('causal row identity differs')
       got=np.asarray(row['logits'],dtype=np.float64)
       if got.shape!=v.shape or not np.isfinite(got).all() or not np.isfinite(v).all():raise ValueError('finite logits required')
       error=float(np.max(np.abs(got-v)));maximum=max(maximum,error);scene_max=max(scene_max,error);done+=1
       if not np.allclose(got,v,atol=1e-4,rtol=1e-4):
        failed+=1;scene_failed+=1;errors.write(json.dumps({'sequence_id':record['sequence_id'],'row':int(i),'actual':got.tolist(),'reference':v.tolist(),'max_absolute_error':error})+'\n')
     if stream.read().strip():raise ValueError('extra CUDA rows')
    results.append(dict(sequence_id=record['sequence_id'],rows=record['nodes'],failed_rows=scene_failed,max_absolute_error=scene_max))
    print(json.dumps(dict(seed=args.seed,completed_rows=done,failed_rows=failed)),flush=True)
   if done!=receipt['rows'] or done!=sum(r['nodes'] for r in records):raise ValueError('full row total differs')
   if any(sha(p)!=h for p,h in pins.items()):raise ValueError('input changed during independent audit')
   if 'torch' in sys.modules:raise ValueError('Torch imported during independent verification')
   base.new(out/'acceptance-receipt.json',dict(seed=args.seed,rows=done,sequences=results,full_real_row_CUDA_numeric_pass=failed==0,failed_rows=failed,max_absolute_error=maximum,atol=1e-4,rtol=1e-4,input_sha256=pins,source_sha256=sha(__file__),no_Torch_imports='torch' not in sys.modules,full_forest_replay_accepted=False,paper_metrics_complete=False))
   if failed:raise ValueError('numeric failures retained at original tolerance')
 except BaseException as e:
  base.new(out/'failure.json',dict(error_type=type(e).__name__,error=str(e),completed_rows=done,failed_rows=failed,automatic_retry=False));raise
if __name__=='__main__':verify(json.load(sys.stdin))
