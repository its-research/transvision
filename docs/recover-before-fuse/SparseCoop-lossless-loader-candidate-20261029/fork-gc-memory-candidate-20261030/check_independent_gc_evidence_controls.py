"""Synthetic metadata and real source bytes only. No torch/worker/model imports."""
from pathlib import Path
import copy,datetime,hashlib,json
import validate_gc_worker_evidence as v
G=Path(__file__).resolve().parent

def raw(x):return (json.dumps(x,sort_keys=True)+'\n').encode()
def fixture():
    pins=json.loads((G/'gc-control-source-pins.json').read_bytes());files={'_executed_sources/'+n:(G/n).read_bytes() for n in pins['sources']}
    r=dict(passed=True,entry_sha256=pins['sources']['run_gc_fork_pipeline_control.py']['sha256'],executed_source_sha256={n:x['sha256'] for n,x in pins['sources'].items()},coverage=dict(unique_compared_batches=64,unique_compared_samples=384,delivered_batches_both_phases=128,delivered_samples_both_phases=768,all_complete_bytes_layout_worker_RNG_equal=True),source_admission=dict(source_files=132,input_members=4402,plan_sha256=v.PLAN,input_manifest_sha256=v.MANIFEST,codec_sha256=v.CODEC),runtime=dict(python='3.8.20',torch='1.13.0+cu116',numpy='1.23.5',mmcv='1.7.1',mmdet='2.28.2'),all_parent_post4_RNG_equal=True,native_NCCL_world_not_created=True,prefetched_undelivered_samples_not_numerically_qualified=True,simultaneous192workers_qualified=False,model_or_optimizer_run=False,formal_same_resource_performance_claimed=False,OOM_fixed=False,full_training_admitted=False,actual_workers_per_group=24,largest_simultaneous_group=24,explicit_sampler_ranks=8,original_prefetch_factor=2,maximum_scheduled_batches_per_group=52,maximum_scheduled_sample_fetches_total=9984,wall_seconds=10.,process_CPU_seconds=5.,records={p:[] for p in v.PHASES},initializer_policy_records={p:[] for p in v.PHASES},parent_observations={p:[] for p in v.PHASES})
    for phase in v.PHASES:
        for side in v.SIDES:
            for rank in range(8):
                root='%s/%s/sampler-rank-%d/'%(phase,side,rank);pids=list(range(1000+rank*24,1024+rank*24));parent=500
                trace=[dict(phase='native_original_loader_iterator_begin',rank=rank,workers=24,prefetch=2,batch=6,memory=dict(pid=parent)),dict(phase='native_original24_workers_started',rank=rank,worker_pids=pids,memory=dict(pid=parent))];workers=[]
                for i,pid in enumerate(pids):
                    w=dict(rank=rank,worker_id=i,pid=pid,parent_pid=parent,original_initializer_keywords=dict(num_workers=24,rank=rank,seed=1337),original_initializer_source_sha256=v.BUILDER,after_original_initializer_rng_sha256='a'*64,GC=dict(enabled=True,frozen_objects=10 if phase=='candidate' else 0,thresholds=[700,10,10],counts=[10,1,0]),own_memory=dict(pid=pid));workers.append(w);files[root+'gc-worker-rank-%d-id-%d.json'%(rank,i)]=raw(w)
                for batch in range(4):
                    row=dict(phase='native_complete_batch_transport_verified',rank=rank,delivered_batches=batch+1,worker_id=batch,worker_pid=pids[batch],raw_image_bytes=37601280,wire_image_bytes=100000,complete_batch_sha256='b'*64,worker_rng_sha256='c'*64,parent_decode_rng_unchanged=True,worker_transport_rng_unchanged=True)
                    trace.append(row);r['records'][phase].append(dict(row,side=side,batch=batch))
                files[root+'transport-rank-%d.jsonl'%rank]=b''.join(raw(x) for x in trace)
                r['initializer_policy_records'][phase].append(dict(side=side,rank=rank,records=workers))
                r['parent_observations'][phase].append(dict(side=side,rank=rank,after4_parent_RNG='d'*64,nonsimultaneous_samples_not_family_peak=True,source_proof=dict(source_sha256=v.FUSED,prior_Linux_pair_task='7132a4e2b01c4eb69871ce4d6c983aa8',downstream_transform_objects_preserved=True,binding_RNG_unchanged=True,model_or_optimizer_modified=False),worker_PSS_USS_observations=[dict(pid=pid,available=True,PSS_bytes=100000,USS_bytes=50000,identity=dict(pid=pid,parent_pid=parent,start_ticks=100),simultaneous_family_memory_total=False) for pid in pids]))
                if phase=='candidate':
                    files[root+'gc-parent-rank-%d.json'%rank]=raw(dict(kind='parent_fork_GC_window_closed_v1',rank=rank,parent_pid=parent,parent_enabled_and_unfrozen_status_restored=True,generation_ages_or_counts_unchanged_not_claimed=True,original_workers=24,original_prefetch=2,original_batch_size=6,before=dict(enabled=True,frozen_objects=0,thresholds=[700,10,10]),after=dict(enabled=True,frozen_objects=0,thresholds=[700,10,10]),frozen_count_during_fork=10))
    files['gc-worker-pipeline-result.json']=raw(r);return r,files,pins

def main():
    results=[];r,f,p=fixture();proof=v.validate_gc_evidence(r,f,p);assert proof['complete_output_files']==825 and proof['actual_worker_initializations']==768
    results.append(dict(name='synthetic_full_scope_positive_not_Linux_evidence',passed=True))
    cases={
      'passed_false':lambda r,f,p:r.update(passed=False),
      'wrong_runtime':lambda r,f,p:r['runtime'].update(torch='2.6.0'),
      'wrong_manifest':lambda r,f,p:r['source_admission'].update(input_manifest_sha256='0'*64),
      'reduced24workers':lambda r,f,p:r.update(actual_workers_per_group=1),
      'changed_prefetch':lambda r,f,p:r.update(original_prefetch_factor=1),
      'false192claim':lambda r,f,p:r.update(simultaneous192workers_qualified=True),
      'false_modelclaim':lambda r,f,p:r.update(model_or_optimizer_run=True),
      'false_memoryclaim':lambda r,f,p:r.update(formal_same_resource_performance_claimed=True),
      'false_OOMclaim':lambda r,f,p:r.update(OOM_fixed=True),
      'wrong_fetch_bound':lambda r,f,p:r.update(maximum_scheduled_sample_fetches_total=768),
      'missing_batch':lambda r,f,p:r['records']['candidate'].pop(),
      'duplicate_batch':lambda r,f,p:r['records']['candidate'].__setitem__(1,copy.deepcopy(r['records']['candidate'][0])),
      'altered_batch_SHA':lambda r,f,p:r['records']['candidate'][0].update(complete_batch_sha256='e'*64),
      'altered_parent_rng':lambda r,f,p:r['parent_observations']['candidate'][0].update(after4_parent_RNG='e'*64),
      'missing_worker_init':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'].pop(),
      'wrong_worker_pid':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'][0].update(pid=9999),
      'altered_worker_rng':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'][0].update(after_original_initializer_rng_sha256='f'*64),
      'missing_freeze':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'][0]['GC'].update(frozen_objects=0),
      'changed_initializer':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'][0].update(original_initializer_source_sha256='e'*64),
      'worker_seed_changed':lambda r,f,p:r['initializer_policy_records']['candidate'][0]['records'][0]['original_initializer_keywords'].update(seed=3407),
      'wrong_memory_parent':lambda r,f,p:r['parent_observations']['candidate'][0]['worker_PSS_USS_observations'][0]['identity'].update(parent_pid=1),
      'sum_memory_claim':lambda r,f,p:r['parent_observations']['candidate'][0]['worker_PSS_USS_observations'][0].update(simultaneous_family_memory_total=True),
      'missing_source_bytes':lambda r,f,p:f.pop('_executed_sources/fork_gc_lifecycle.py'),
      'source_tamper':lambda r,f,p:f.__setitem__('_executed_sources/fork_gc_lifecycle.py',b'changed'),
      'missing_trace':lambda r,f,p:f.pop('baseline/vehicle-side/sampler-rank-0/transport-rank-0.jsonl'),
      'extra_file':lambda r,f,p:f.__setitem__('unexpected.json',b'{}'),
      'missing_parent_restore_receipt':lambda r,f,p:f.pop('candidate/vehicle-side/sampler-rank-0/gc-parent-rank-0.json'),
    }
    # Synchronize matching raw files for semantic mutations: do not reject only due to a stale report copy.
    for name,mutate in cases.items():
        r,f,p=fixture();mutate(r,f,p)
        for phase in v.PHASES:
            for group in r['initializer_policy_records'][phase]:
                for w in group['records']:
                    path='%s/%s/sampler-rank-%d/gc-worker-rank-%d-id-%d.json'%(phase,group['side'],group['rank'],group['rank'],w['worker_id'])
                    f[path]=raw(w)
        for phase in v.PHASES:
            for batchrow in r['records'][phase]:
                path='%s/%s/sampler-rank-%d/transport-rank-%d.jsonl'%(phase,batchrow['side'],batchrow['rank'],batchrow['rank'])
                if path in f:
                    rows=[v.strict_json(line) for line in f[path].splitlines()]
                    rows[2+batchrow['batch']]={k:val for k,val in batchrow.items() if k not in ('side','batch')}
                    f[path]=b''.join(raw(item) for item in rows)
        f['gc-worker-pipeline-result.json']=raw(r)
        try:v.validate_gc_evidence(r,f,p)
        except (AssertionError,KeyError,ValueError,TypeError):results.append(dict(name=name,passed=True))
        else:raise AssertionError('tamper accepted: '+name)
    for name,raw_value in [('duplicate_json_key',b'{"a":1,"a":2}'),('nonfinite_json',b'{"a":NaN}')]:
        try:v.strict_json(raw_value)
        except ValueError:results.append(dict(name=name,passed=True))
        else:raise AssertionError(name)
    # Missing smaps evidence remains unknown; it is never converted to a zero-memory result.
    r,f,p=fixture();s=r['parent_observations']['candidate'][0]['worker_PSS_USS_observations'][0];s.update(available=False,PSS_bytes=None,USS_bytes=None);s.pop('identity');f['gc-worker-pipeline-result.json']=raw(r)
    proof=v.validate_gc_evidence(r,f,p);assert proof['unknown_worker_memory_samples']==1 and not proof['memory_benefit_proven'];results.append(dict(name='missing_memory_stays_unknown_not_zero',passed=True))
    out=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=len(results),results=results,scope='synthetic metadata and real8source bytes only',actual_Linux_workers_started=0,model_or_optimizer_run=False,original192worker_gate_passed=False,OOM_fixed=False,source_SHA={n:hashlib.sha256((G/n).read_bytes()).hexdigest() for n in ['validate_gc_worker_evidence.py','collect_gc_control_directory.py','run_gc_fork_pipeline_control.py','gc-control-source-pins.json']})
    (G/'gc-independent-evidence-rejection-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(checks=len(results),actual_workers=0,model_run=False)))
if __name__=='__main__':main()
