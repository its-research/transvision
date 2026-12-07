"""Real original builder construction only; zero fork/worker/model calls."""
from pathlib import Path
import ast,copy,hashlib,itertools,json,random,sys,datetime
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'test-support'))
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torch.utils.data.sampler import Sampler
from mmcv.parallel import collate
from functools import partial
from compare_frozen_pipeline_boundary import rng_digest
from gc_native_loader import bind_gc_original_native_builder,GCForkNativeLoader,SeedAndPolicyReceipt
from fork_gc_lifecycle import OriginalWorkerInitializerAfterFreeze
A=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/author-source')
B=A/'projects/mmdet3d_plugin/datasets/builder.py';S=A/'projects/mmdet3d_plugin/datasets/samplers/group_in_batch_sampler.py'
rank=0
sampler_namespace=dict(np=np,torch=torch,itertools=itertools,copy=copy,Sampler=Sampler,get_dist_info=lambda:(0,1))
t=ast.parse(S.read_text());nodes=[n for n in t.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(S),'exec'),sampler_namespace)
ns=dict(sampler_namespace,DataLoader=DataLoader,partial=partial,collate=collate,get_dist_info=lambda:(rank,8),random=random)
t=ast.parse(B.read_text());nodes=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name in ('build_dataloader','worker_init_fn')]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(B),'exec'),ns)
original=ns['build_dataloader'];candidate=bind_gc_original_native_builder(original)
class Fixture(Dataset):
 def __init__(self):self.flag=np.repeat(np.arange(64),4);self.keep_consistent_seq_aug=True
 def __len__(self):return len(self.flag)
 def get_augmentation(self):return {'resize':float(np.random.uniform(.48,.54)),'flip':bool(np.random.randint(2))}
 def __getitem__(self,index):raise RuntimeError('construction-only; no worker starts')
def seed():random.seed(1337);np.random.seed(1337);torch.manual_seed(1337)
checks=[]
assert candidate.__code__ is original.__code__ and candidate.__defaults__==original.__defaults__
checks.append('author_builder_code_object_and_defaults_unchanged')
for rank in range(8):
 seed();a=original(Fixture(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner');ra=rng_digest()
 seed();b=candidate(Fixture(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner');rb=rng_digest()
 assert isinstance(b,GCForkNativeLoader) and ra==rb
 assert b.num_workers==a.num_workers==24 and b.prefetch_factor==a.prefetch_factor==2
 assert b.batch_sampler.rank==a.batch_sampler.rank==rank and b.batch_sampler.world_size==8 and b.batch_sampler.batch_size==6
 wrapped=b.worker_init_fn;assert isinstance(wrapped,OriginalWorkerInitializerAfterFreeze)
 inside=wrapped.original_initializer;assert isinstance(inside,SeedAndPolicyReceipt)
 actual=inside.original_initializer;assert actual.func is a.worker_init_fn.func and actual.keywords==a.worker_init_fn.keywords
 assert not b.gc_window.used and not b.gc_window.active
 checks.append('rank%d_original_sampler_batch_prefetch_seed_and_RNG_constructed_without_iteration'%rank)
for workers,batch,prefetch in [(23,6,2),(24,5,2),(24,6,1)]:
 try:candidate(Fixture(),batch,workers,8,dist=True,seed=1337,runner_type='IterBasedRunner',prefetch_factor=prefetch)
 except ValueError:checks.append('reject_changed_original_loader_contract_'+str((workers,batch,prefetch)))
 else:raise AssertionError('bad contract admitted')
old=P.parent/'fused-image-prefix-candidate-20261030/native-eight-rank-candidate'
for name in ['qualified_native_loader.py','lossless_image_loader.py','compare_frozen_pipeline_boundary.py','fused_prefix.py','readonly_memory_attribution.py']:
 assert (P/name).read_bytes()==(old/name).read_bytes();checks.append('prior_qualified_source_bytes_preserved_'+name)
for path in P.glob('*.py'):ast.parse(path.read_text(),feature_version=(3,8))
checks.append('all_candidate_sources_Python38_parse')
result=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),actual_worker_processes_started=0,actual_model_or_optimizer_calls=0,actual_Linux_fork_fidelity_tested=False,OOM_fixed=False,actual_parent_GC_modified=False,new_GPU_CPU_RAM_thread_or_affinity_limits=False,publication=False)
(P/'gc-loader-construction-and-source-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=len(checks),workers_started=0,model_executed=False,Linux_fork_tested=False)))
