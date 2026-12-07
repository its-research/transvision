"""One-step author eight-rank runtime qualification, never full training acceptance."""
import os,json,time,datetime,traceback,logging,random,resource,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from mmcv import Config
from mmcv.parallel import MMDistributedDataParallel
from mmcv.runner import IterBasedRunner,Fp16OptimizerHook,build_optimizer
import projects.mmdet3d_plugin
from mmdet.models import build_detector
from mmdet.datasets import build_dataset
from projects.mmdet3d_plugin.datasets.builder import build_dataloader
from qualified_native_loader import bind_original_native_builder,read_own_memory,bind_fused_dataset
from gc_native_loader import bind_gc_original_native_builder
rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==8
root=Path(os.environ['QUALIFICATION_OUTPUT']);side=os.environ['QUALIFICATION_SIDE'];started=time.monotonic()
r=dict(rank=rank,world_size=world,side=side,full_training_admitted=False,independent_numeric_acceptance=False,scope='author eight-rank original per-card batch6 one-step runtime admission')
def progress(stage):
 print(json.dumps(dict(rank=rank,side=side,stage=stage,wall=time.monotonic()-started,memory=read_own_memory())),flush=True)
try:
 torch.cuda.set_device(local);dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=20));progress('NCCL_initialized')
 random.seed(1337);np.random.seed(1337);torch.manual_seed(1337);torch.cuda.manual_seed_all(1337)
 cfg=Config.fromfile('projects/configs/V2X-Seq-SPD-2hz/'+side+'/sparsecoop_v1-1_r50_544x960_bs6x8_800e.py')
 assert cfg.data.samples_per_gpu==6 and cfg.fp16.loss_scale==32.0 and cfg.runner.type=='IterBasedRunner'
 r.update(original_budget=dict(cfg.runner),original_workers_per_gpu=cfg.data.workers_per_gpu,original_optimizer=dict(cfg.optimizer),original_loss_scale=cfg.fp16.loss_scale,original_grad_clip=dict(cfg.optimizer_config.grad_clip))
 dataset,fused_prefix_proof=bind_fused_dataset(build_dataset(cfg.data.train))
 r['fused_prefix_binding']=fused_prefix_proof
 loader=bind_gc_original_native_builder(build_dataloader)(dataset,6,cfg.data.workers_per_gpu,8,dist=True,seed=1337,runner_type=cfg.runner.type)
 assert type(loader).__name__=='GCForkNativeLoader' and loader.num_workers==24 and loader.prefetch_factor==2 and loader.batch_sampler.batch_size==6
 gc_source=Path(__file__).resolve().parent
 assert hashlib.sha256((gc_source/'gc_native_loader.py').read_bytes()).hexdigest()=='a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9'
 assert hashlib.sha256((gc_source/'fork_gc_lifecycle.py').read_bytes()).hexdigest()=='28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb'
 assert hashlib.sha256((gc_source/'complete-GC24-control-source-proof.json').read_bytes()).hexdigest()=='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
 r['gc_fork_binding']=dict(kind='qualified_Linux24worker_GC_lifecycle_native_trial_v1',loader_class=type(loader).__name__,gc_source_SHA256='a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9',lifecycle_source_SHA256='28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb',prior_control_task='49b7ee412456475d9514b7f78ccbada6',prior_control_proof_SHA256='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca',original_model_loss_optimizer_changed=False)
 r['sampler']=type(loader.batch_sampler).__name__;r['dataset_rows']=len(dataset);progress('dataset_and_original_loader_ready')
 model=build_detector(cfg.model);logging.getLogger('mmcv').setLevel(logging.ERROR);model.init_weights()
 model=MMDistributedDataParallel(model.cuda(),device_ids=[local],broadcast_buffers=False,find_unused_parameters=cfg.get('find_unused_parameters',False))
 optimizer=build_optimizer(model,cfg.optimizer);logger=logging.getLogger('eight_rank');logger.addHandler(logging.NullHandler())
 runner=IterBasedRunner(model=model,optimizer=optimizer,work_dir=str(root/('rank-'+str(rank))),logger=logger,max_iters=1,meta={})
 hook=Fp16OptimizerHook(**cfg.optimizer_config,**cfg.fp16,distributed=True)
 runner.register_training_hooks(cfg.lr_config,hook,None,None,None);progress('original_DDP_optimizer_ready')
 runner.run([loader],[('train',1)]);torch.cuda.synchronize();progress('optimizer_step_completed')
 assert runner.iter==1 and all(torch.isfinite(p).all().item() for p in model.parameters()) and optimizer.state
 r.update(passed=True,iterations=runner.iter,batch_size=6,global_batch_size=48,loss_logs=runner.outputs.get('log_vars'),optimizer_states=len(optimizer.state),cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),process_cpu_seconds=time.process_time(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 dist.barrier();dist.destroy_process_group()
except BaseException as e:
 r.update(passed=False,error=repr(e),traceback=traceback.format_exc())
finally:
 r.update(at=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.monotonic()-started)
 (root/('rank-'+str(rank)+'.json')).write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
if not r['passed']:raise SystemExit(1)
