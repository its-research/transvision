"""Mac CPU transport controls; not original Linux pipeline/model acceptance."""
from pathlib import Path
import ast
import copy
from dataclasses import replace
from functools import partial
import hashlib
import itertools
import json
import pickle
import random
import statistics
import sys
import time
import types
import zlib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'test-support'))
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torch.utils.data.sampler import Sampler
from mmcv.parallel import collate,DataContainer as DC
from lossless_image_loader import (encode_image,decode_image,ImageTransportCollate,
                                  LosslessImageDataLoader,bind_original_builder,_replace_image)

AUTHOR=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024/author-source')
BUILDER=AUTHOR/'projects/mmdet3d_plugin/datasets/builder.py'
SAMPLER=AUTHOR/'projects/mmdet3d_plugin/datasets/samplers/group_in_batch_sampler.py'
assert hashlib.sha256(SAMPLER.read_bytes()).hexdigest()=='876dbff61e373e0f3a410361349359de9dd6d49edf762af7554aafa25f02f5fd'
TEST_RANK=0

# Execute the original definitions unchanged, with only imports resolved locally.
# The control uses explicit world/rank arguments but no NCCL group; sync(seed=1337)
# therefore returns that same seed. This does not qualify actual distributed setup.
sampler_namespace={'np':np,'torch':torch,'itertools':itertools,'copy':copy,'Sampler':Sampler,
                   'get_dist_info':lambda:(0,1)}
sampler_tree=ast.parse(SAMPLER.read_text())
sampler_defs=[x for x in sampler_tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef))]
exec(compile(ast.Module(body=sampler_defs,type_ignores=[]),str(SAMPLER),'exec'),sampler_namespace)
GroupInBatchSampler=sampler_namespace['GroupInBatchSampler']
builder_tree=ast.parse(BUILDER.read_text())
builder_defs=[x for x in builder_tree.body if isinstance(x,ast.FunctionDef) and x.name in ('build_dataloader','worker_init_fn')]
namespace=globals()
namespace['get_dist_info']=lambda:(TEST_RANK,8)
exec(compile(ast.Module(body=builder_defs,type_ignores=[]),str(BUILDER),'exec'),namespace)
original_builder=build_dataloader
candidate_builder=bind_original_builder(original_builder)
assert candidate_builder.__code__ is original_builder.__code__

class FixtureDataset(Dataset):
    def __init__(self):
        self.flag=np.repeat(np.arange(64),4)
        self.keep_consistent_seq_aug=True
        self.images=None
    def __len__(self):return len(self.flag)
    def get_augmentation(self):
        return {'resize':float(np.random.uniform(.48,.54)),'flip':bool(np.random.randint(2))}
    def __getitem__(self,request):
        if self.images is None:self.images=np.load(HERE/'six-real-resized-image-fixtures.npy',mmap_mode='r',allow_pickle=False)
        idx=request['idx'];array=self.images[idx%6].copy()
        # Deliberate worker RNG observations, not a claim of frozen augmentation.
        draws=np.array([random.random(),np.random.random(),torch.rand(()).item()],dtype=np.float64)
        return {'img':DC(torch.from_numpy(array),stack=True),
                'gt_bboxes_3d':DC(torch.tensor([[idx,1,2,3,4,5]],dtype=torch.float32),stack=False),
                'img_metas':DC({'idx':idx,'augmentation':request['aug_config'],'draws':draws},cpu_only=True),
                'timestamp':float(idx)}

def fingerprint(value):
    if isinstance(value,torch.Tensor):return ('tensor',str(value.dtype),tuple(value.shape),tuple(value.stride()),hashlib.sha256(value.numpy().tobytes()).hexdigest())
    if isinstance(value,np.ndarray):return ('array',str(value.dtype),value.shape,hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value,DC):return ('DC',value.stack,value.cpu_only,value.padding_value,value.pad_dims,fingerprint(value.data))
    if isinstance(value,dict):return ('dict',tuple((k,fingerprint(v)) for k,v in value.items()))
    if isinstance(value,(list,tuple)):return (type(value).__name__,tuple(fingerprint(v) for v in value))
    return value

def rng_fingerprint():
    return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state(),torch.random.get_rng_state().numpy().tobytes()),protocol=4)).hexdigest()

def seed():random.seed(1337);np.random.seed(1337);torch.manual_seed(1337)

def loader_control(builder):
    seed();dataset=FixtureDataset()
    # Bounded Mac control only: 2 workers, original per-batch6 and prefetch2.
    # Production candidate does not rewrite the supplied original24-worker value.
    loader=builder(dataset,6,2,8,dist=True,seed=1337,runner_type='IterBasedRunner',multiprocessing_context='spawn')
    before=rng_fingerprint();started=time.monotonic();iterator=iter(loader);out=[]
    try:
        for _ in range(4):
            batch=next(iterator)
            after_delivery=rng_fingerprint()
            shared_draws=np.random.random(13).tolist()
            out.append({'batch':fingerprint(batch),'parent_rng_after_delivery':after_delivery,'parent_shared_draws':shared_draws})
    finally:
        internal=iterator.original if hasattr(iterator,'original') else iterator
        # These are this script's bounded local test workers, never experiment PIDs.
        internal._shutdown_workers()
    return {'before_iter_rng':before,'batches':out,'final_rng':rng_fingerprint(),'wall_seconds':time.monotonic()-started}

def main():
    proof=json.loads((HERE/'fixture-source-proof.json').read_text())
    assert hashlib.sha256(Path(proof['path']).read_bytes()).hexdigest()==proof['sha256']
    cases=[]
    def check(name,fn,reject=False):
        try:fn()
        except (ValueError,zlib.error) as e:
            assert reject,(name,str(e));cases.append({'name':name,'rejection':str(e),'passed':True})
        else:
            assert not reject,name;cases.append({'name':name,'passed':True})
    bits=np.array([0,0x80000000,0x7f800000,0xff800000,0x7fc01234,1,0x807fffff,0x3f800000]*128,dtype=np.uint32)
    special=torch.from_numpy(bits.view(np.float32).reshape(1,1,4,256))
    seed();state=rng_fingerprint();packet=encode_image(special);restored=decode_image(packet)
    check('special_float_payload_bits_and_RNG',lambda:assert_equal(special.numpy().tobytes(),restored.numpy().tobytes()))
    assert state==rng_fingerprint()
    for name,p in [('hash',replace(packet,sha256='0'*64)),('shape',replace(packet,shape=(1,1,4,255))),('extent',replace(packet,raw_bytes=packet.raw_bytes-1)),('stride',replace(packet,strides=(99,99,99,99))),('truncated',replace(packet,payload=packet.payload[:-1])),('trailing',replace(packet,payload=packet.payload+b'extra')),('codec',replace(packet,codec='unknown'))]:
        check('reject_'+name,lambda p=p:decode_image(p),True)
    check('reject_transposed_tensor',lambda:encode_image(special.transpose(2,3)),True)
    check('reject_float16',lambda:encode_image(special.half()),True)
    check('reject_grad_tensor',lambda:encode_image(special.clone().requires_grad_()),True)
    check('reject_same_extent_reshaped_layout',lambda:decode_image(replace(packet,shape=(1,1,8,128),strides=(1024,1024,128,1))),True)

    samples=FixtureDataset();samples.images=np.load(proof['path'],mmap_mode='r',allow_pickle=False)
    raw_samples=[samples[{'idx':i,'aug_config':{'resize':.5,'flip':False}}] for i in range(6)]
    original=collate(raw_samples,samples_per_gpu=6);transmit=ImageTransportCollate(partial(collate,samples_per_gpu=6))
    enc_times=[];dec_times=[];compressed=[]
    for _ in range(3):
        rng=rng_fingerprint();start=time.monotonic();encoded=transmit(raw_samples);enc_times.append(time.monotonic()-start)
        packet=encoded['img'].data[0];compressed.append(len(packet.payload))
        start=time.monotonic();decoded=_replace_image(encoded,decode_image,packed=False);dec_times.append(time.monotonic()-start)
        assert fingerprint(original)==fingerprint(decoded) and rng==rng_fingerprint()
    check('full6_real_image_batch_original_mmcv_collate_byte_exact',lambda:assert_equal(fingerprint(original),fingerprint(decoded)))
    check('non_image_fields_preserved_identity',lambda:assert_equal(all(decoded[k] is encoded[k] for k in decoded if k!='img'),True))
    # Verify all original8 virtual-rank loader configurations without spawning192 workers.
    global TEST_RANK
    contracts=[]
    for rank in range(8):
        TEST_RANK=rank;seed();a=original_builder(FixtureDataset(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner')
        seed();b=candidate_builder(FixtureDataset(),6,24,8,dist=True,seed=1337,runner_type='IterBasedRunner')
        assert a.num_workers==b.num_workers==24 and a.prefetch_factor==b.prefetch_factor==2
        assert type(a.batch_sampler)==type(b.batch_sampler) and a.batch_sampler.batch_size==b.batch_sampler.batch_size==6
        assert a.batch_sampler.rank==b.batch_sampler.rank==rank and a.batch_sampler.world_size==b.batch_sampler.world_size==8
        assert a.worker_init_fn.func is b.worker_init_fn.func and a.worker_init_fn.keywords==b.worker_init_fn.keywords
        contracts.append({'rank':rank,'workers':24,'prefetch':2,'batch':6,'sampler_code_unchanged':True,'worker_seed_function_unchanged':True})
    TEST_RANK=0
    first=loader_control(original_builder);second=loader_control(candidate_builder)
    assert {k:v for k,v in first.items() if k!='wall_seconds'}=={k:v for k,v in second.items() if k!='wall_seconds'}
    check('real_spawn_DataLoader4_batches_order_all_fields_and_parent_worker_RNG',lambda:assert_equal(first['batches'],second['batches']))
    report={'kind':'Mac CPU actual torch transport controls, not full SparseCoop qualification','python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'candidate_sha256':hashlib.sha256((HERE/'lossless_image_loader.py').read_bytes()).hexdigest(),'source_fixture':proof,'controls':cases,'all_passed':True,'original_virtual8_rank_construction':contracts,'original_builder_code_object_unchanged':True,'mmcv_collate_and_DataContainer_frozen_source_used':True,'raw_image_batch_bytes':packet.raw_bytes,'compressed_image_batch_bytes':compressed,'image_payload_reduction_fraction':1-statistics.median(compressed)/packet.raw_bytes,'pack_with_original_collate_median_seconds':statistics.median(enc_times),'unpack_median_seconds':statistics.median(dec_times),'actual_two_worker_spawn_control':{'batch_size':6,'prefetch':2,'batches':4,'original_wall_seconds':first['wall_seconds'],'candidate_wall_seconds':second['wall_seconds'],'entire_batch_and_rng_bitwise_equal':True},'original_linux_PyTorch_runtime_tested':False,'original_full_photometric_pipeline_tested':False,'eight_rank_model_loss_gradient_optimizer_parity_proven':False,'actual_192_worker_peak_memory_measured':False,'OOM_fixed':False,'remote_task_submitted':False}
    with (HERE/'transport-control-results-v2.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print(json.dumps({k:report[k] for k in ('all_passed','raw_image_batch_bytes','compressed_image_batch_bytes','image_payload_reduction_fraction','pack_with_original_collate_median_seconds','unpack_median_seconds','actual_two_worker_spawn_control','OOM_fixed','remote_task_submitted')},indent=2))

def assert_equal(a,b):
    assert a==b

if __name__=='__main__':main()
