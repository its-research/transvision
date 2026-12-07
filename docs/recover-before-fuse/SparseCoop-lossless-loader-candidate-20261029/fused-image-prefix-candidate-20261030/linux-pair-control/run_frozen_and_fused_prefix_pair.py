"""Original frozen Linux pipeline twice; exact complete-batch and post-pipeline RNG.

64 unique batches/384 samples, each evaluated by original and fused pipelines.
Serial CPU boundary fidelity only. Not original worker RNG/concurrency or training.
"""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sys,traceback
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def exact_rows(original,candidate):
 expected={(s,r,b) for s in ['vehicle-side','infrastructure-side'] for r in range(8) for b in range(4)}
 keys=lambda rows:[(r['side'],r['sampler_rank'],r['batch_index']) for r in rows]
 if len(original)!=64 or len(candidate)!=64 or keys(original)!=keys(candidate) or set(keys(original))!=expected:
  raise ValueError('exact original64-batch coverage/order required')
 for a,b in zip(original,candidate):
  for key in ['request_sha256','batch_sha256','post_pipeline_rng_sha256','image_shape','raw_bytes','wire_bytes','codec']:
   if a[key]!=b[key]:raise ValueError('original/fused complete pipeline mismatch: '+key)
  for row in (a,b):
   if not all(row[k] is True for k in ['all_fields_and_layout_byte_equal','RNG_unchanged','non_image_objects_preserved']):raise ValueError('original transport checks required')
 return dict(unique_batches=64,unique_samples=384,pipeline_batches_executed=128,pipeline_samples_processed=768,post_pipeline_rng_comparisons=64,complete_batch_comparisons=64)

def paired_digest(old,new,stats):
 def call(value):
  before=old.rng_digest();a=old.fingerprint(value);b=new.fingerprint(value)
  if a!=b or old.rng_digest()!=before:raise ValueError('independent original/candidate full fingerprint or RNG differs')
  stats['calls']+=1
  if isinstance(value,dict) and 'img' in value:stats['complete_batch_calls']+=1
  return hashlib.sha256(json.dumps(b,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
 return call

def run_one(module,argv,output):
 original_compare=module.compare_batch
 def compare(batch):
  row=original_compare(batch);row['post_pipeline_rng_sha256']=module.rng_digest();return row
 module.compare_batch=compare
 try:
  sys.argv=argv[:];sys.argv[sys.argv.index('--output')+1]=str(output)
  code=None
  try:module.main()
  except SystemExit as exc:code=exc.code
  if code!=0:raise RuntimeError('frozen pipeline phase failed')
 finally:module.compare_batch=original_compare
 result=json.loads((output/'boundary-result.json').read_bytes())
 if not result['passed'] or result['batches']!=64 or result['samples']!=384:raise ValueError('incomplete pipeline')
 return result

def main():
 if sys.flags.optimize:raise RuntimeError('enabled assertions required')
 pins=json.loads((P/'pair-source-pins.json').read_bytes())
 for name,pin in pins.items():
  if (P/name).stat().st_size!=pin['bytes'] or sha(P/name)!=pin['sha256']:raise ValueError('source identity changed: '+name)
 assert pins['frozen_original_boundary.py']['sha256']=='365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953'
 old=load('independent_original_pipeline',P/'frozen_original_boundary.py');new=load('zero_copy_pipeline_digest',P/'compare_frozen_pipeline_boundary.py')
 stats=dict(calls=0,complete_batch_calls=0);new.digest=paired_digest(old,new,stats)
 argv=sys.argv[:];assert argv.count('--output')==1
 output=Path(argv[argv.index('--output')+1]).absolute();output.mkdir(exist_ok=False)
 builds=[]
 try:
  baseline=run_one(old,argv,output/'baseline')
  from fused_prefix import SourceBoundFusedImagePrefix
  import mmdet.datasets
  original_builder=mmdet.datasets.build_dataset
  def build_bound_dataset(cfg,*args,**kwargs):
   dataset=original_builder(cfg,*args,**kwargs);transforms=dataset.pipeline.transforms
   if type(transforms) is not list or len(transforms)<2:raise ValueError('original Compose prefix required')
   fused=SourceBoundFusedImagePrefix(*transforms[:2])
   dataset.pipeline.transforms=[fused]+transforms[2:]
   if any(a is not b for a,b in zip(dataset.pipeline.transforms[1:],transforms[2:])):raise ValueError('downstream transform identity changed')
   builds.append(1);return dataset
  mmdet.datasets.build_dataset=build_bound_dataset
  try:candidate=run_one(new,argv,output/'candidate')
  finally:mmdet.datasets.build_dataset=original_builder
  coverage=exact_rows(baseline['records'],candidate['records'])
  assert len(builds)==16 and stats==dict(calls=256,complete_batch_calls=192)
  assert baseline['source_admission']==candidate['source_admission'] and baseline['runtime']==candidate['runtime']
  for n,pin in pins.items():assert sha(P/n)==pin['sha256']
  for name in ['boundary-result.json','boundary-batches.jsonl']:(output/name).write_bytes((output/'candidate'/name).read_bytes())
  pair=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=True,coverage=coverage,fingerprint_comparisons=stats,source_pins=pins,all_recursive_fingerprints_and_RNG_equal=True,all_original_vs_fused_pipeline_batches_and_rng_equal=True,guarded_original_prefix_bindings=len(builds),baseline_report_sha256=sha(output/'baseline/boundary-result.json'),candidate_report_sha256=sha(output/'candidate/boundary-result.json'),baseline_entry_sha256=pins['frozen_original_boundary.py']['sha256'],candidate_entry_sha256=pins['compare_frozen_pipeline_boundary.py']['sha256'],old_digest_source_independently_retained=True,serial_order=['baseline','candidate'],shared_cache_timing_not_formal_same_resource=True,model_step_run=False,original192worker_memory_qualified=False,OOM_fixed=False,full_training_admitted=False)
  (output/'original-vs-fused-prefix-pair.json').write_text(json.dumps(pair,indent=2)+'\n')
 except BaseException as exc:
  (output/'pair-failure.json').write_text(json.dumps(dict(error=repr(exc),traceback=traceback.format_exc(),partial_builds=len(builds),fingerprint_comparisons=stats),indent=2)+'\n');raise
 finally:sys.argv=argv
if __name__=='__main__':main()
