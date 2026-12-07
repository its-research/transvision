"""Independent stdlib reader. Never imports the producer, torch or dataset.

Only original24-worker pipeline fidelity is accepted. Memory benefit, native
192-worker qualification, optimization steps and training remain unproven.
"""
import hashlib,json,math
from heap_evidence_contract import validate_heap_files
SIDES=('vehicle-side','infrastructure-side')
PHASES=('baseline','candidate')
PLAN='eb1b14fe46aa99e7696e9fbfe1832fc00cb5b0a6ce1edc3ba6a0440000eb2c62'
MANIFEST='bec9c6a6a999ffdfc1ddfdd0abb3aa4ca9ad1a07f634fcb95ed1a2d30c9ebaec'
CODEC='00cfb4ab78ac3a63dad186bcdbca15d8760b2bcb5258ef76d9c735389b45b4c4'
FUSED='fddf67c9e401e658da0c91dfeb54802b82aa484856f10c45f03c9777b99f53ec'
BUILDER='34bc29c469370eb88c8ae4ae9fb6f857a26bc014de92664bb6def26005ddaecc'
# Fixed author source is extracted once during preparation, never from runtime reports.


def sha(raw):return hashlib.sha256(raw).hexdigest()
def hexsha(v):assert type(v) is str and len(v)==64 and set(v)<=set('0123456789abcdef')
def number(v):assert type(v) in (int,float) and math.isfinite(v) and v>=0

def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate JSON key')
            result[key]=value
        return result
    def reject(value):raise ValueError('non-finite JSON constant: '+value)
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=reject)


def grouped(rows,grid,key):
    assert type(rows) is list and len(rows)==len(grid)
    result={}
    for row in rows:
        k=tuple(row[n] for n in key)
        assert k in grid and k not in result
        result[k]=row
    assert set(result)==grid
    return result


def validate_gc_evidence(r,files,pins):
    assert strict_json(files['gc-worker-pipeline-result.json'])==r
    assert all(set(r[k])==set(PHASES) for k in ['records','parent_observations','initializer_policy_records'])
    sources=pins['sources'];assert len(sources)==11
    assert r['executed_source_sha256']=={n:v['sha256'] for n,v in sources.items()}
    for name,v in sources.items():
        raw=files['_executed_sources/'+name]
        assert type(raw) is bytes and len(raw)==v['bytes'] and sha(raw)==v['sha256']
    assert r['entry_sha256']==sources['run_gc_fork_pipeline_control.py']['sha256']
    assert r['passed'] is True and r['coverage']==dict(unique_compared_batches=64,unique_compared_samples=384,delivered_batches_both_phases=128,delivered_samples_both_phases=768,all_complete_bytes_layout_worker_RNG_equal=True)
    assert r['source_admission']==dict(source_files=132,input_members=4402,plan_sha256=PLAN,input_manifest_sha256=MANIFEST,codec_sha256=CODEC)
    versions=r['runtime'];assert versions['python'].startswith('3.8.')
    for k,v in dict(torch='1.13.0+cu116',numpy='1.23.5',mmcv='1.7.1',mmdet='2.28.2').items():assert versions[k]==v
    for k in ['all_parent_post4_RNG_equal','native_NCCL_world_not_created','prefetched_undelivered_samples_not_numerically_qualified']:assert r[k] is True
    for k in ['simultaneous192workers_qualified','model_or_optimizer_run','formal_same_resource_performance_claimed','OOM_fixed','full_training_admitted']:assert r[k] is False
    for k,v in dict(actual_workers_per_group=24,largest_simultaneous_group=24,explicit_sampler_ranks=8,original_prefetch_factor=2,maximum_scheduled_batches_per_group=52,maximum_scheduled_sample_fetches_total=9984).items():assert type(r[k]) is int and r[k]==v
    number(r['wall_seconds']);number(r['process_CPU_seconds'])
    grids={(s,k,b) for s in SIDES for k in range(8) for b in range(4)}
    rankgrid={(s,k) for s in SIDES for k in range(8)}
    expected_files={'gc-worker-pipeline-result.json'}|{'_executed_sources/'+n for n in sources}
    batches={};inits={};parents={};known_memory=0;unknown_memory=0
    for phase in PHASES:
        batches[phase]=grouped(r['records'][phase],grids,('side','rank','batch'))
        inits[phase]=grouped(r['initializer_policy_records'][phase],rankgrid,('side','rank'))
        parents[phase]=grouped(r['parent_observations'][phase],rankgrid,('side','rank'))
        for side,rank in rankgrid:
            root='%s/%s/sampler-rank-%d/'%(phase,side,rank)
            tracefile=root+'transport-rank-%d.jsonl'%rank;expected_files.add(tracefile)
            lines=[strict_json(line) for line in files[tracefile].splitlines()]
            assert len(lines)==6 and lines[0]['phase']=='native_original_loader_iterator_begin' and lines[1]['phase']=='native_original24_workers_started'
            assert all(row['rank']==rank for row in lines)
            begin,start=lines[:2];assert (begin['workers'],begin['prefetch'],begin['batch'])==(24,2,6)
            worker_pids=start['worker_pids'];assert len(worker_pids)==len(set(worker_pids))==24 and all(type(p) is int and p>0 for p in worker_pids)
            parent_pid=begin['memory']['pid'];assert type(parent_pid) is int and parent_pid>0 and parent_pid not in worker_pids and start['memory']['pid']==parent_pid
            reported=inits[phase][(side,rank)]['records'];assert len(reported)==24
            ids=set()
            for w in reported:
                wid=w['worker_id'];assert type(wid) is int and wid in range(24) and wid not in ids;ids.add(wid)
                name=root+'gc-worker-rank-%d-id-%d.json'%(rank,wid);expected_files.add(name)
                assert strict_json(files[name])==w
                assert w['rank']==rank and w['pid']==worker_pids[wid] and w['parent_pid']==parent_pid
                assert w['original_initializer_keywords']==dict(num_workers=24,rank=rank,seed=1337)
                assert w['original_initializer_source_sha256']==BUILDER
                hexsha(w['after_original_initializer_rng_sha256'])
                assert w['GC']['enabled'] is True
                assert type(w['GC']['frozen_objects']) is int and (w['GC']['frozen_objects']>0)==(phase=='candidate')
                if phase=='baseline':assert w['GC']['frozen_objects']==0
                assert len(w['GC']['thresholds'])==3 and len(w['GC']['counts'])==3
                assert w['own_memory']['pid']==w['pid']
            for batch,row in enumerate(lines[2:]):
                assert row['phase']=='native_complete_batch_transport_verified' and row['delivered_batches']==batch+1
                wid=row['worker_id'];assert type(wid) is int and wid in range(24) and row['worker_pid']==worker_pids[wid]
                assert row['raw_image_bytes']==37601280 and type(row['wire_image_bytes']) is int and 0<row['wire_image_bytes']<=37601280
                assert row['parent_decode_rng_unchanged'] is True and row['worker_transport_rng_unchanged'] is True
                hexsha(row['complete_batch_sha256']);hexsha(row['worker_rng_sha256'])
                assert dict(row,side=side,batch=batch)==batches[phase][(side,rank,batch)]
            parent=parents[phase][(side,rank)];hexsha(parent['after4_parent_RNG'])
            assert parent['nonsimultaneous_samples_not_family_peak'] is True
            proof=parent['source_proof'];assert proof['source_sha256']==FUSED and proof['prior_Linux_pair_task']=='7132a4e2b01c4eb69871ce4d6c983aa8'
            assert proof['downstream_transform_objects_preserved'] is True and proof['binding_RNG_unchanged'] is True and proof['model_or_optimizer_modified'] is False
            samples=parent['worker_PSS_USS_observations'];assert len(samples)==24 and {x['pid'] for x in samples}==set(worker_pids)
            for sample in samples:
                assert sample['simultaneous_family_memory_total'] is False
                if sample['available']:
                    assert sample['identity']['pid']==sample['pid'] and sample['identity']['parent_pid']==parent_pid
                    number(sample['PSS_bytes'])
                    if sample['USS_bytes'] is not None:number(sample['USS_bytes']);known_memory+=1
                    else:unknown_memory+=1
                else:assert sample['PSS_bytes'] is None and sample['USS_bytes'] is None;unknown_memory+=1
            if phase=='candidate':
                name=root+'gc-parent-rank-%d.json'%rank;expected_files.add(name);p=strict_json(files[name])
                assert p['kind']=='parent_fork_GC_window_closed_v1' and p['rank']==rank and p['parent_pid']==parent_pid
                assert p['parent_enabled_and_unfrozen_status_restored'] is True and p['generation_ages_or_counts_unchanged_not_claimed'] is True
                assert (p['original_workers'],p['original_prefetch'],p['original_batch_size'])==(24,2,6)
                assert p['before']['enabled'] is p['after']['enabled'] is True and p['before']['frozen_objects']==p['after']['frozen_objects']==0
                assert p['before']['thresholds']==p['after']['thresholds'] and p['frozen_count_during_fork']>0
    heap_files=validate_heap_files(r,files,pins)
    expected_files.update(heap_files)
    assert set(files)==expected_files and len(expected_files)==828+len(heap_files)
    for key in grids:
        a,b=batches['baseline'][key],batches['candidate'][key]
        for name in ['complete_batch_sha256','worker_rng_sha256','raw_image_bytes','wire_image_bytes','delivered_batches']:assert a[name]==b[name]
    for key in rankgrid:
        a,b=parents['baseline'][key],parents['candidate'][key]
        assert a['after4_parent_RNG']==b['after4_parent_RNG'] and a['source_proof']==b['source_proof']
        wa={x['worker_id']:x for x in inits['baseline'][key]['records']};wb={x['worker_id']:x for x in inits['candidate'][key]['records']}
        for wid in range(24):
            assert wa[wid]['after_original_initializer_rng_sha256']==wb[wid]['after_original_initializer_rng_sha256']
            assert wa[wid]['GC']['thresholds']==wb[wid]['GC']['thresholds']
    return dict(unique_compared_batches=64,unique_compared_samples=384,actual_worker_initializations=768,source_files=11,complete_output_files=len(expected_files),known_worker_memory_samples=known_memory,unknown_worker_memory_samples=unknown_memory,full_bytes_layout_and_worker_parent_RNG_equal=True,actual_Linux24worker_control_qualified=True,original192worker_model_qualified=False,memory_benefit_proven=False,OOM_fixed=False,full_training_admitted=False)
