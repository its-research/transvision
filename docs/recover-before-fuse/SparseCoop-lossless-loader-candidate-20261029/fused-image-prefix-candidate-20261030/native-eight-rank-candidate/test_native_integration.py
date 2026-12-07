"""Bounded local controls; no native Linux/GPU/model/concurrent192-worker claim."""
from pathlib import Path
import ast,copy,hashlib,itertools,json,os,pickle,random,sys,time
from dataclasses import replace
from functools import partial
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parents[1]/'test-support'))
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torch.utils.data.sampler import Sampler
from mmcv.parallel import DataContainer,collate
from compare_frozen_pipeline_boundary import digest,rng_digest
from qualified_native_loader import AttestedCollate,decode_envelope,AttestedIterator,bind_original_native_builder,NativeAttestedLoader
ORIGINAL=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card/qualify_eight_rank.py')
AUTHOR=ORIGINAL.parent.parent/'author-source'
BUILDER=AUTHOR/'projects/mmdet3d_plugin/datasets/builder.py'
SAMPLER=AUTHOR/'projects/mmdet3d_plugin/datasets/samplers/group_in_batch_sampler.py'
TEST_RANK=0
sampler_namespace={'np':np,'torch':torch,'itertools':itertools,'copy':copy,'Sampler':Sampler,'get_dist_info':lambda:(0,1)}
t=ast.parse(SAMPLER.read_text());exec(compile(ast.Module(body=[x for x in t.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))],type_ignores=[]),str(SAMPLER),'exec'),sampler_namespace)
GroupInBatchSampler=sampler_namespace['GroupInBatchSampler']
namespace=globals();namespace['get_dist_info']=lambda:(TEST_RANK,8)
t=ast.parse(BUILDER.read_text());exec(compile(ast.Module(body=[x for x in t.body if isinstance(x,ast.FunctionDef) and x.name in ('build_dataloader','worker_init_fn')],type_ignores=[]),str(BUILDER),'exec'),namespace)
original_builder=build_dataloader
candidate=bind_original_native_builder(original_builder)
class Fixture(Dataset):
 def __init__(self):self.flag=np.repeat(np.arange(64),4);self.keep_consistent_seq_aug=True
 def __len__(self):return len(self.flag)
 def get_augmentation(self):return {'resize':float(np.random.uniform(.48,.54)),'flip':bool(np.random.randint(2))}
 def __getitem__(self,index):raise RuntimeError('construction-only24-worker control; no worker starts')
def seed():random.seed(1337);np.random.seed(1337);torch.manual_seed(1337)
def run():
 cases=[]
 def ok(name,fn,reject=False):
  try:fn()
  except (ValueError,TypeError,AssertionError) as exc:
   if not reject:raise
   cases.append({'name':name,'passed':True,'rejected':type(exc).__name__})
  else:
   if reject:raise AssertionError('did not reject '+name)
   cases.append({'name':name,'passed':True})
 src=ORIGINAL.read_text();new=(P/'qualify_eight_rank.py').read_text()
 reconstructed=new.replace('from qualified_native_loader import bind_original_native_builder,read_own_memory,bind_fused_dataset\n','').replace(" dataset,fused_prefix_proof=bind_fused_dataset(build_dataset(cfg.data.train))\n r['fused_prefix_binding']=fused_prefix_proof",' dataset=build_dataset(cfg.data.train)').replace('loader=bind_original_native_builder(build_dataloader)(', 'loader=build_dataloader(').replace('stage=stage,wall=time.monotonic()-started,memory=read_own_memory())','stage=stage,wall=time.monotonic()-started)')
 assert reconstructed==src
 ok('frozen_model_loss_optimizer_step_and_all_other_original_lines_byte_exact',lambda:None)
 for f in ('qualified_native_loader.py','qualify_eight_rank.py'):ast.parse((P/f).read_text(),feature_version=(3,8))
 ok('Python38_parse',lambda:None)
 assert candidate.__code__ is original_builder.__code__ and candidate.__defaults__==original_builder.__defaults__
 ok('original_builder_code_object_defaults_and_worker_function_preserved',lambda:None)
 global TEST_RANK
 for rank in range(8):
  TEST_RANK=rank;seed();a=original_builder(Fixture(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner');after_a=rng_digest()
  seed();b=candidate(Fixture(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner');after_b=rng_digest()
  assert after_a==after_b and a.num_workers==b.num_workers==24 and a.prefetch_factor==b.prefetch_factor==2
  assert type(a.batch_sampler) is type(b.batch_sampler) and a.batch_sampler.rank==b.batch_sampler.rank==rank
  assert a.batch_sampler.batch_size==b.batch_sampler.batch_size==6 and a.batch_sampler.world_size==b.batch_sampler.world_size==8
  assert a.worker_init_fn.func is b.worker_init_fn.func and a.worker_init_fn.keywords==b.worker_init_fn.keywords
 ok('all8_rank_loader_construction_sampler_worker_seed_prefetch_and_RNG_preserved',lambda:None)
 TEST_RANK=0
 for workers,batch,prefetch in [(23,6,2),(24,5,2),(24,6,1)]:
  ok('reject_native_contract_'+str((workers,batch,prefetch)),lambda w=workers,n=batch,p=prefetch:candidate(Fixture(),n,w,8,dist=True,seed=1337,runner_type='IterBasedRunner',prefetch_factor=p),True)
 proof=json.loads((P.parents[1]/'fixture-source-proof.json').read_text());arr_path=Path(proof['path']);assert hashlib.sha256(arr_path.read_bytes()).hexdigest()==proof['sha256']
 arr=np.load(arr_path,mmap_mode='r',allow_pickle=False)
 samples=[{'img':DataContainer(torch.from_numpy(arr[i].copy()),stack=True),'img_metas':DataContainer({'idx':i,'bytes':b'raw','pose':np.arange(16,dtype=np.float64).reshape(4,4)},cpu_only=True),'gt':DataContainer(torch.tensor([[i,2,3]],dtype=torch.float32),stack=False)} for i in range(6)]
 original=collate(samples,samples_per_gpu=6);fingerprint=digest(original)
 seed();before=rng_digest();envelope=AttestedCollate(partial(collate,samples_per_gpu=6))(samples);assert before==rng_digest()
 payload=pickle.dumps(envelope,protocol=4);wire=pickle.loads(payload);before=rng_digest();restored=decode_envelope(wire)
 assert rng_digest()==before and digest(restored)==fingerprint and digest(original)==fingerprint
 ok('full_real6_image_batch_all_fields_layout_pickle_and_RNG_exact',lambda:None)
 ok('reject_tampered_complete_batch_SHA',lambda:decode_envelope(replace(wire,complete_batch_sha256='0'*64)),True)
 mutated=copy.deepcopy(wire.packed_batch);mutated['img_metas']._data[0][0]['idx']=777
 ok('reject_nonimage_metadata_changed_in_transport',lambda:decode_envelope(replace(wire,packed_batch=mutated)),True)
 ok('reject_missing_attestation',lambda:decode_envelope(original),True)
 emitted=[];seed();before=rng_digest();it=AttestedIterator(iter([wire]),emitted.append);out=next(it)
 assert digest(out)==fingerprint and before==rng_digest() and emitted[0]['delivered_batches']==1
 ok('parent_iterator_returns_only_verified_original_batch_without_RNG_draw',lambda:None)
 records={'scope':'local Mac software controls only; no model or192-worker launch','at':time.time(),'python':sys.version,'torch':torch.__version__,'controls':cases,'all_passed':True,'fixture_source':proof,'full_batch_sha256':fingerprint,'raw_bytes':wire.raw_image_bytes,'image_wire_bytes':wire.wire_image_bytes,'actual_spawned_workers':0,'native_Linux_tested':False,'eight_rank_model_qualified':False,'OOM_fixed':False,'remote_task_submitted':False}
 with (P/'local-native-integration-controls.json').open('x') as f:json.dump(records,f,indent=2);f.write('\n')
 print(json.dumps({k:records[k] for k in ('all_passed','raw_bytes','image_wire_bytes','actual_spawned_workers','native_Linux_tested','OOM_fixed')}))
if __name__=='__main__':run()
