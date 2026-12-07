"""Undeployed Linux24-worker GC control; no model, optimizer or NCCL group.

For each of2sides*8explicit sampler ranks, compare4delivered batch6 groups under
original/fork-GC policy. One24-worker group at a time, prefetch2 retained; this
is NOT simultaneous192-worker admission. Original prefetch may schedule up to
52batches per group(9984sample fetches across32groups), not just768delivered
sample executions. Only64unique delivered batches/384samples are compared.
"""
from pathlib import Path
from dataclasses import dataclass
import argparse,datetime,gc,hashlib,json,multiprocessing,os,random,time,traceback,types
import compare_frozen_pipeline_boundary as frozen
from qualified_native_loader import bind_original_native_builder,bind_fused_dataset
from heap_gc_native_loader import bind_heap_gc_original_native_builder
from torch113_source_gate import require_original_torch_sources
from readonly_memory_attribution import process_snapshot

SIDES=['vehicle-side','infrastructure-side']

@dataclass(frozen=True)
class BaselineInitializerReceipt:
    original_initializer: object
    rank: int
    def __call__(self,worker_id):
        result=self.original_initializer(worker_id);before=frozen.rng_digest()
        source=Path(self.original_initializer.func.__code__.co_filename)
        from fork_gc_lifecycle import gc_metadata
        from qualified_native_loader import read_own_memory
        row=dict(kind='original_initializer_without_GC_change_v1',rank=self.rank,
            worker_id=worker_id,pid=os.getpid(),parent_pid=os.getppid(),
            original_initializer_keywords=dict(self.original_initializer.keywords),
            original_initializer_source_sha256=frozen.sha(source),GC=gc_metadata(),
            own_memory=read_own_memory(),after_original_initializer_rng_sha256=before)
        assert before==frozen.rng_digest()
        root=Path(os.environ['QUALIFICATION_OUTPUT']).resolve(strict=True)
        with (root/('gc-worker-rank-%d-id-%d.json'%(self.rank,worker_id))).open('x') as stream:
            json.dump(row,stream);stream.write('\n')
        return result


def explicit_sampler_rank(original,rank):
    namespace=dict(original.__globals__)
    namespace['get_dist_info']=lambda:(rank,8)
    bound=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    bound.__kwdefaults__=original.__kwdefaults__
    return bound


def compare_delivered_rows(rows):
    expected={(side,rank,batch) for side in SIDES for rank in range(8) for batch in range(4)}
    groups={}
    for phase in ['baseline','candidate']:
        actual=rows[phase];assert len(actual)==64
        grouped={}
        for row in actual:
            key=(row['side'],row['rank'],row['batch']);assert key in expected and key not in grouped
            assert row['delivered_batches']==row['batch']+1
            assert row['raw_image_bytes']==6*1*3*544*960*4
            assert row['parent_decode_rng_unchanged'] is True and row['worker_transport_rng_unchanged'] is True
            for name in ['complete_batch_sha256','worker_rng_sha256']:
                value=row[name];assert isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)
            grouped[key]=row
        assert set(grouped)==expected;groups[phase]=grouped
    for key in expected:
        a,b=groups['baseline'][key],groups['candidate'][key]
        for name in ['complete_batch_sha256','worker_rng_sha256','raw_image_bytes','wire_image_bytes','delivered_batches']:
            assert a[name]==b[name],(key,name)
    return dict(unique_compared_batches=64,unique_compared_samples=384,delivered_batches_both_phases=128,delivered_samples_both_phases=768,all_complete_bytes_layout_worker_RNG_equal=True)


def wait_init_reports(root,rank,worker_pids):
    started=time.monotonic();paths=[root/('gc-worker-rank-%d-id-%d.json'%(rank,i)) for i in range(24)]
    while not all(path.exists() for path in paths):
        if time.monotonic()-started>60:raise RuntimeError('actual24original worker initializer reports missing')
        time.sleep(.02)
    rows=[json.loads(p.read_bytes()) for p in paths]
    assert {r['pid'] for r in rows}==set(worker_pids)
    assert {r['worker_id'] for r in rows}==set(range(24))
    assert all(r['rank']==rank and r['parent_pid']==os.getpid() for r in rows)
    assert all(r['original_initializer_keywords']==dict(num_workers=24,rank=rank,seed=1337) for r in rows)
    return rows


def run(args,result):
    if multiprocessing.get_context().get_start_method()!='fork':raise ValueError('originalLinux fork context required')
    result['source_admission']=frozen.source_admission(args)
    import numpy as np
    import torch,mmcv,mmdet
    import projects.mmdet3d_plugin
    from mmcv import Config
    from mmcv.runner import get_dist_info
    from mmdet.datasets import build_dataset
    from projects.mmdet3d_plugin.datasets.builder import build_dataloader
    if get_dist_info()!=(0,1) or torch.cuda.is_initialized():raise ValueError('CPU logical sampler ranks only; no native distributed/CUDA group')
    result['runtime']=dict(python=__import__('sys').version,torch=torch.__version__,numpy=np.__version__,mmcv=mmcv.__version__,mmdet=mmdet.__version__)
    if not (result['runtime']['python'].startswith('3.8.') and result['runtime']['torch']=='1.13.0+cu116' and result['runtime']['numpy']=='1.23.5' and result['runtime']['mmcv']=='1.7.1' and result['runtime']['mmdet']=='2.28.2'):
        raise ValueError('exact qualified frozen numerical runtime required')
    result['heap_Torch_source_gate_before']=require_original_torch_sources(torch)
    os.chdir(args.dataset_root);records={p:[] for p in ['baseline','candidate']};parents={p:[] for p in records};initializers={p:[] for p in records}
    for side in SIDES:
        cfg=Config.fromfile('projects/configs/V2X-Seq-SPD-2hz/'+side+'/sparsecoop_v1-1_r50_544x960_bs6x8_800e.py')
        assert cfg.data.samples_per_gpu==6 and cfg.data.workers_per_gpu==24 and cfg.fp16.loss_scale==32
        for rank in range(8):
            for phase in ['baseline','candidate']:
                random.seed(1337);np.random.seed(1337);torch.manual_seed(1337)
                root=args.output/phase/side/('sampler-rank-%d'%rank);root.mkdir(parents=True,exist_ok=False)
                os.environ['RANK']=str(rank);os.environ['WORLD_SIZE']='8';os.environ['QUALIFICATION_OUTPUT']=str(root)
                dataset,source_proof=bind_fused_dataset(build_dataset(cfg.data.train))
                builder=bind_original_native_builder(build_dataloader) if phase=='baseline' else bind_heap_gc_original_native_builder(build_dataloader)
                loader=explicit_sampler_rank(builder,rank)(dataset,6,24,8,dist=True,seed=1337,runner_type=cfg.runner.type)
                assert loader.num_workers==24 and loader.prefetch_factor==2 and loader.batch_sampler.batch_size==6
                if phase=='baseline':loader.worker_init_fn=BaselineInitializerReceipt(loader.worker_init_fn,rank)
                iterator=None
                try:
                    iterator=iter(loader)
                    begin=[json.loads(x) for x in (root/('transport-rank-%d.jsonl'%rank)).read_text().splitlines()]
                    workers=next(x['worker_pids'] for x in begin if x['phase']=='native_original24_workers_started')
                    init=wait_init_reports(root,rank,workers)
                    assert all(row['GC']['enabled'] for row in init)
                    assert all((row['GC']['frozen_objects']>0)==(phase=='candidate') for row in init)
                    initializers[phase].append(dict(side=side,rank=rank,records=init))
                    for batch_id in range(4):
                        batch=next(iterator)
                        trace=[json.loads(x) for x in (root/('transport-rank-%d.jsonl'%rank)).read_text().splitlines()]
                        row=[x for x in trace if x['phase']=='native_complete_batch_transport_verified'][-1]
                        assert frozen.digest(batch)==row['complete_batch_sha256']
                        records[phase].append(dict(row,side=side,batch=batch_id))
                        print(json.dumps(dict(stage='gc_worker_pipeline_delivered',policy=phase,side=side,rank=rank,batch=batch_id)),flush=True)
                        del batch
                    parents[phase].append(dict(side=side,rank=rank,after4_parent_RNG=frozen.rng_digest(),source_proof=source_proof,
                        worker_PSS_USS_observations=[process_snapshot(pid) for pid in workers],nonsimultaneous_samples_not_family_peak=True))
                finally:
                    if iterator is not None:
                        # Standard cleanup of this control's own original iterator only.
                        iterator.original._shutdown_workers()
                    del iterator,loader,dataset
                # Parent flags restored by candidate; default GC remains for next case.
                assert gc.isenabled() and gc.get_freeze_count()==0
    coverage=compare_delivered_rows(records)
    for baseline,candidate in zip(parents['baseline'],parents['candidate']):
        assert (baseline['side'],baseline['rank'])==(candidate['side'],candidate['rank'])
        assert baseline['after4_parent_RNG']==candidate['after4_parent_RNG']
        assert baseline['source_proof']==candidate['source_proof']
    assert not torch.cuda.is_initialized()
    result['heap_Torch_source_gate_after']=require_original_torch_sources(torch)
    assert result['heap_Torch_source_gate_before']==result['heap_Torch_source_gate_after']
    result.update(passed=True,coverage=coverage,records=records,parent_observations=parents,initializer_policy_records=initializers,
        all_parent_post4_RNG_equal=True,actual_workers_per_group=24,largest_simultaneous_group=24,
        explicit_sampler_ranks=8,native_NCCL_world_not_created=True,simultaneous192workers_qualified=False,
        original_prefetch_factor=2,maximum_scheduled_batches_per_group=52,maximum_scheduled_sample_fetches_total=9984,
        prefetched_undelivered_samples_not_numerically_qualified=True,model_or_optimizer_run=False,
        formal_same_resource_performance_claimed=False,OOM_fixed=False,full_training_admitted=False)


def main():
    import sys
    if sys.flags.optimize:raise RuntimeError('enabled assertions required')
    parser=argparse.ArgumentParser()
    for name in ['plan','manifest','work-root','dataset-root','output']:parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    for name in ['plan','manifest','work_root','dataset_root','output']:setattr(args,name,getattr(args,name).absolute())
    args.output.mkdir(exist_ok=False);start=time.monotonic();r=dict(passed=False,scope='frozenCPU original24worker per logical rank GC-fork and child fetch-heap-release control;no model;not192simultaneous',entry_sha256=frozen.sha(__file__))
    try:
        sources=['fork_gc_lifecycle.py','gc_native_loader.py','qualified_native_loader.py','lossless_image_loader.py','compare_frozen_pipeline_boundary.py','fused_prefix.py','readonly_memory_attribution.py','run_gc_fork_pipeline_control.py','fetch_heap_release.py','heap_gc_native_loader.py','torch113_source_gate.py']
        source_root=args.output/'_executed_sources';source_root.mkdir(exist_ok=False)
        r['executed_source_sha256']={}
        for name in sources:
            raw=(Path(__file__).resolve().parent/name).read_bytes()
            (source_root/name).write_bytes(raw)
            r['executed_source_sha256'][name]=hashlib.sha256(raw).hexdigest()
        run(args,r)
    except BaseException as exc:r.update(error=repr(exc),traceback=traceback.format_exc());raise
    finally:
        r.update(at=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.monotonic()-start,process_CPU_seconds=time.process_time())
        (args.output/'gc-worker-pipeline-result.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
