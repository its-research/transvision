"""Independent collected baseline/candidate report checks; no module/model execution."""
def validate_pair(pair,phases,phase_lines,report_hashes):
    assert set(phases)==set(phase_lines)==set(report_hashes)=={'baseline','candidate'}
    assert pair['passed'] is True and pair['all_original_vs_fused_pipeline_batches_and_rng_equal'] is True
    assert pair['coverage']==dict(unique_batches=64,unique_samples=384,pipeline_batches_executed=128,pipeline_samples_processed=768,post_pipeline_rng_comparisons=64,complete_batch_comparisons=64)
    assert pair['fingerprint_comparisons']==dict(calls=256,complete_batch_calls=192)
    assert pair['guarded_original_prefix_bindings']==16 and pair['serial_order']==['baseline','candidate']
    assert pair['shared_cache_timing_not_formal_same_resource'] is True
    for key in ['model_step_run','original192worker_memory_qualified','OOM_fixed','full_training_admitted']:assert pair[key] is False
    grid={(side,rank,batch) for side in ['vehicle-side','infrastructure-side'] for rank in range(8) for batch in range(4)}
    entries=dict(baseline='365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953',candidate='dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d')
    for phase,b in phases.items():
        assert pair[phase+'_report_sha256']==report_hashes[phase]
        assert pair[phase+'_entry_sha256']==b['entry_sha256']==entries[phase]
        assert b['passed'] is True and b['batches']==64 and b['samples']==384 and b['batch_size']==6
        assert b['full_frozen_dataset_pipeline_executed'] is True
        for key in ['full_training_admitted','native_eight_rank_qualified','original_192_worker_concurrency_tested','model_step_run','worker_RNG_replay_claimed','OOM_fixed']:assert b[key] is False
        assert b['records']==phase_lines[phase] and len(b['records'])==64
        keys=[(r['side'],r['sampler_rank'],r['batch_index']) for r in b['records']]
        assert len(set(keys))==64 and set(keys)==grid
        for row in b['records']:
            assert row['image_shape']==[6,1,3,544,960] and row['raw_bytes']==37601280
            assert 0<row['wire_bytes']<=row['raw_bytes'] and row['codec'] in ['raw','zlib1']
            for k in ['all_fields_and_layout_byte_equal','RNG_unchanged','non_image_objects_preserved']:assert row[k] is True
            for k in ['request_sha256','batch_sha256','post_pipeline_rng_sha256']:assert len(row[k])==64 and all(v in '0123456789abcdef' for v in row[k])
    assert phases['baseline']['source_admission']==phases['candidate']['source_admission']
    assert phases['baseline']['runtime']==phases['candidate']['runtime']
    for a,b in zip(phases['baseline']['records'],phases['candidate']['records']):
        for key in ['side','sampler_rank','batch_index','request_sha256','batch_sha256','post_pipeline_rng_sha256','image_shape','raw_bytes','wire_bytes','codec']:assert a[key]==b[key]
    return dict(full_original_vs_fused_unique_batches=64,unique_samples=384,each_phase_batches=64,all64_complete_bytes_layout_and_post_pipeline_rng_equal=True,original192worker_memory_qualified=False,model_qualified=False,OOM_fixed=False)
