"""Source/metadata rejection controls only. No worker, GPU or model execution."""
from pathlib import Path
import ast,copy,datetime,hashlib,json,sys
from types import SimpleNamespace
P=Path(__file__).resolve().parent;OLD=P.parents[1]/'zero-copy-batch-digest-candidate-20261030/native-memory-attribution-candidate'
sys.path.insert(0,str(P.parents[1]/'test-support'))
import numpy as np
import qualified_native_loader as loader
from fused_prefix import SOURCE_SHA
from validate_fused_rank_proof import validate_fused_rows
checks=[]
def check(name,fn,reject=False):
 try:fn()
 except (AssertionError,ValueError,TypeError,KeyError):
  if not reject:raise
 else:
  if reject:raise AssertionError('accepted invalid control: '+name)
 checks.append(dict(name=name,passed=True,synthetic_or_source_only=True))
def require(value):assert value

def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
old=funcs(OLD/'qualified_native_loader.py');new=funcs(P/'qualified_native_loader.py')
for name in old:check('original_transport_and_loader_AST_preserved_'+name,lambda name=name:require(old[name]==new[name]))
a,b=funcs(OLD/'native-eight-rank-bootstrap.py'),funcs(P/'native-eight-rank-bootstrap.py')
check('all_prior_bootstrap_runtime_resource_input_model_memory_functions_AST_exact',lambda:require(a==b))
for name in ['validate_native_transport.py','readonly_memory_attribution.py','execution-plan.json','compare_frozen_pipeline_boundary.py','lossless_image_loader.py']:
 check('prior_source_bytes_exact_'+name,lambda name=name:require((P/name).read_bytes()==(OLD/name).read_bytes()))
check('all_original_complete_collector_gates_byte_exact',lambda:require((P/'collect_native_outputs_base.py').read_bytes()==(OLD/'collect_native_outputs.py').read_bytes()))
check('Linux_byte_qualified_fusion_source_exact',lambda:require((P/'fused_prefix.py').read_bytes()==(P.parent/'linux-pair-control/fused_prefix.py').read_bytes()))
# Use the exact frozen constructors and method code; images/models are never called.
class Registry:
 def register_module(self):return lambda x:x
root=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/author-source/projects/mmdet3d_plugin/datasets/pipelines')
ns=dict(np=np,PIPELINES=Registry(),mmcv=SimpleNamespace())
for filename,classname in [('loading.py','LoadMultiViewImageFromFiles'),('augment.py','ResizeCropFlipImage')]:
 path=root/filename;assert hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE_SHA[filename]
 node=next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.ClassDef) and x.name==classname)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
def fixture():return SimpleNamespace(pipeline=SimpleNamespace(transforms=[ns['LoadMultiViewImageFromFiles'](to_float32=True),ns['ResizeCropFlipImage'](),object(),object()]))
dataset=fixture();prior=list(dataset.pipeline.transforms);rng=loader.rng_digest();bound,proof=loader.bind_fused_dataset(dataset)
check('binding_preserves_dataset_downstream_objects_and_RNG',lambda:require(bound is dataset and len(dataset.pipeline.transforms)==3 and all(x is y for x,y in zip(dataset.pipeline.transforms[1:],prior[2:])) and loader.rng_digest()==rng))
check('frozen_original_prefix_and_proof_identity',lambda:require(proof['original_transform_count']==4 and proof['downstream_transform_count']==2 and proof['original_source_SHA']==SOURCE_SHA and proof['binding_RNG_unchanged']))
check('reject_binding_twice',lambda:loader.bind_fused_dataset(dataset),True)
for label,value in [('short_prefix',[object()]),('wrong_type',tuple(prior)),('wrong_classes',[object(),object()])]:
 bad=SimpleNamespace(pipeline=SimpleNamespace(transforms=value));before=bad.pipeline.transforms
 check('reject_'+label,lambda bad=bad:loader.bind_fused_dataset(bad),True)
 check('rejected_'+label+'_does_not_mutate',lambda bad=bad,before=before:require(bad.pipeline.transforms is before))
original=loader.FUSED_PREFIX_SHA;loader.FUSED_PREFIX_SHA='0'*64
try:check('reject_fused_source_SHA_mismatch',lambda:loader.bind_fused_dataset(fixture()),True)
finally:loader.FUSED_PREFIX_SHA=original
# Synthetic complete rank evidence validates only the additional collector gate.
result={side:[dict(rank=rank,side=side,passed=True,world_size=8,fused_prefix_binding=copy.deepcopy(proof)) for rank in range(8)] for side in ['vehicle-side','infrastructure-side']}
check('all16_synthetic_rank_prefix_sources_accepted_by_additional_gate',lambda:validate_fused_rows(result))
for key,value in [('source_sha256','0'*64),('original_source_SHA',{}),('prior_Linux_pair_task','wrong'),('prior_complete_Linux_pair_proof_sha256','0'*64),('original_prefix_names',[]),('original_transform_count',1),('downstream_transform_count',999),('downstream_transform_objects_preserved',False),('binding_RNG_unchanged',False),('model_or_optimizer_modified',True)]:
 bad=copy.deepcopy(result);bad['vehicle-side'][0]['fused_prefix_binding'][key]=value
 check('reject_report_'+key,lambda bad=bad:validate_fused_rows(bad),True)
for label,change in [('missing_rank',lambda x:x['vehicle-side'].pop()),('duplicate_rank',lambda x:x['vehicle-side'][1].update(rank=0)),('wrong_side',lambda x:x['vehicle-side'][0].update(side='infrastructure-side')),('rank_failed',lambda x:x['vehicle-side'][0].update(passed=False)),('world_changed',lambda x:x['vehicle-side'][0].update(world_size=4)),('missing_binding',lambda x:x['vehicle-side'][0].pop('fused_prefix_binding'))]:
 bad=copy.deepcopy(result);change(bad);check('reject_'+label,lambda bad=bad:validate_fused_rows(bad),True)
# The wrapper must execute original complete collector before inspecting fusion.
tree=ast.parse((P/'collect_native_outputs.py').read_text());main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main')
check('original_collector_runs_first_and_failure_never_promoted',lambda:require(isinstance(main.body[0],ast.Expr) and isinstance(main.body[0].value,ast.Call) and main.body[0].value.func.id=='original_collect'))
for path in P.glob('*.py'):ast.parse(path.read_text(),feature_version=(3,8))
check('all_native_candidate_sources_Python38_parse',lambda:None)
assert not any((P/name).exists() for name in ['native-execution-once.json','native-publication-once.json','specific-new-publication-and-model-once-authorization.json'])
record=dict(at=datetime.datetime.now().astimezone().isoformat(),all_passed=True,checks=checks,model_or_optimizer_executed=False,workers_spawned=0,actual_Linux_model_or_192worker_qualified=False,OOM_fixed=False,publication=False,new_native_attempt=False)
(P/'fused-native-source-and-rank-proof-controls.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(all_passed=True,checks=len(checks))))
