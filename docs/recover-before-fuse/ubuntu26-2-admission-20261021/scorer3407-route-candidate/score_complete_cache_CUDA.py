"""Four-A100 frozen cache/scorer applicability; prediction-only contexts.

All supplied events of every official-test sequence are the candidate
qualification scope for each frozen delay. No tracker/backend is constructed.
This is neither full-cohort forward acceptance nor branch-state acceptance.
"""
import bisect
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def physical_gpu_bindings(properties, expected):
    """Compare exact 128-bit identities, preserving raw Torch evidence."""
    import re
    from uuid import UUID
    pattern = r'[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}'
    def parse(value, require_prefix=False):
        if not isinstance(value, str):
            raise ValueError('GPU UUID must be text')
        if require_prefix and not value.startswith('GPU-'):
            raise ValueError('expected physical UUID requires GPU prefix')
        text = value[4:] if value.startswith('GPU-') else value
        if re.fullmatch(pattern, text) is None:
            raise ValueError('malformed physical GPU UUID')
        return UUID(text)
    planned = [parse(value, True) for value in expected]
    observed = []
    witnesses = []
    for prop in properties:
        native = prop.uuid
        value = parse(str(native))
        raw = list(native.bytes)
        if len(raw) != 16 or any(type(x) is not int or not 0 <= x <= 255 for x in raw):
            raise ValueError('invalid CUDA UUID bytes')
        if bytes(raw) != value.bytes:
            raise ValueError('CUDA UUID text and bytes disagree')
        observed.append(value)
        witnesses.append(dict(GPU_uuid='GPU-'+str(value), torch_uuid_text=str(native), torch_uuid_bytes=raw))
    if len(planned) != 4 or len(observed) != 4 or len(set(planned)) != 4 or len(set(observed)) != 4 or set(planned) != set(observed):
        raise ValueError('visible physical GPUs differ from exact four-card contract')
    return witnesses


def work(rank,base,plan):
    import numpy as np
    import torch
    from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
    from transvision.models.event_track_v2x.paper_nominal_admission import validate
    from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding
    from transvision.models.event_track_v2x.forest_cache_stream import CacheDelivery
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig,cache_detections
    from transvision.models.event_track_v2x.forest_row_context import build_row_contexts
    from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.forest_training import batched_row_logits
    assert plan['world_size']==4 and plan['seed']==3407 and plan['split']=='official_test'
    assert plan['complete_events_per_delay']==1993 and plan['complete_events']==5979
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.cuda.set_device(rank)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==4 and torch.cuda.get_device_capability(rank)==tuple(plan['hardware_contract']['compute_capability'])
    assert plan['hardware_contract']['native_architecture'] in torch.cuda.get_arch_list()
    properties=torch.cuda.get_device_properties(rank)
    bindings=physical_gpu_bindings([torch.cuda.get_device_properties(i) for i in range(4)],plan['expected_GPU_UUIDs'])
    root=Path(base);out=root/f'rank-{rank}';out.mkdir()
    report=dict(rank=rank,GPU_uuid=bindings[rank]['GPU_uuid'],GPU_UUID_witness=bindings[rank],visible_GPU_UUID_witnesses=bindings,native_architectures=torch.cuda.get_arch_list(),
                TF32_matmul=False,TF32_cudnn=False,seed=3407,split='official_test',
                cases=[],branch_state_executed=False,full_cohort_forward_accepted=False,scientific_acceptance=False)
    stage='cache-and-model-admission'
    def save():
        (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        cache=NativePaperCache(root/'cache',plan['cache_manifest_sha256'])
        manifest=json.loads(cache.manifest_json)
        require_vehicle_binding(manifest['producer'])
        assert len(manifest['sequences'])==9 and manifest['split']=='official_test'
        assigned=sorted(manifest['sequences'])[rank::4]
        assert assigned
        first_configuration=json.loads(Path(plan['cases'][0]['configuration']['path']).read_text())
        config=PaperForestTrackingConfig(**first_configuration['state'])
        scorer,checkpoint=load_identity_checkpoint(root/'checkpoint',plan['checkpoint_sha256'],config=config,device=f'cuda:{rank}')
        assert checkpoint['dataset']=='v2v4real' and checkpoint['seed']==3407
        assert checkpoint['frozen_cache_identity']==frozen_cache_identity(cache)
        report.update(model_sha256=checkpoint['model_sha256'],checkpoint_sha256=plan['checkpoint_sha256'],
                      weights_sha256=checkpoint['weights']['sha256'],assigned_sequences=assigned,
                      torch=str(torch.__version__),numpy=np.__version__)
        for case in plan['cases']:
            for name in ('configuration','schedule','nominal_admission'):
                assert sha(case[name]['path'])==case[name]['sha256']
            configuration=json.loads(Path(case['configuration']['path']).read_text())
            assert configuration['state']==first_configuration['state'] and configuration['limits']==first_configuration['limits']
            events=[json.loads(line) for line in Path(case['schedule']['path']).read_bytes().splitlines()]
            assert len(events)==1993
            nominal=validate(cache,events,configuration,case['nominal_admission']['path'],case['nominal_admission']['sha256'])
            assert nominal==case['nominal_binding']
            delay=configuration['nominal_schedule']['remote_delay_us']
            for sequence in assigned:
                stage=f'delay{delay}/{sequence}'
                selected=[e for e in events if e['sequence_id']==sequence]
                assert selected
                origin=min(json.loads(m)['box_reference_timestamp_us'] for key,(_,m) in cache.index.items() if key[0]==sequence)
                observations=[];times=[];contexts=[];decisions=[];receipts=set();values=[];normalized=[];event_reports=[]
                started=time.monotonic()
                for event in selected:
                    new=[]
                    for raw in sorted(event['deliveries'],key=lambda d:(d['arrival_us'],d['side'],d['frame_id'])):
                        delivery=CacheDelivery(**raw);key=(delivery.side,delivery.frame_id)
                        if key in receipts:continue
                        receipts.add(key)
                        frame=cache.load_arrived(delivery,event['decision_us'])
                        new.extend(cache_detections(frame,arrival_us=delivery.arrival_us,decision_us=event['decision_us'],
                            origin_us=origin,candidate_protocol=config.candidate_protocol))
                    def older(lo,hi):
                        start=bisect.bisect_left(times,(lo,-1));stop=bisect.bisect_right(times,(hi,len(observations)))
                        for _,i in times[start:stop]:yield i,observations[i]
                    current=build_row_contexts(new,old_count=len(observations),older_candidates=older,config=config,
                        decision_us=event['decision_us'],sequence_id=sequence)
                    with torch.inference_mode():
                        for start in range(0,len(current),64):
                            batch=current[start:start+64]
                            logits=batched_row_logits(scorer.model,batch,max_nodes=9,max_batch=64,
                                geometry_weight=checkpoint['geometry_weight'],process_noise=config.process_noise)
                            torch.cuda.synchronize(rank)
                            values.extend(value.cpu().double().numpy() for value in logits)
                            for context in batch:
                                factors=scorer(context.observations,context.support,context.decision_us)
                                assert tuple(p for p,_ in factors.rows[-1])==context.support[-1]
                                normalized.append(np.asarray([v for _,v in factors.rows[-1]],dtype=np.float64))
                    for observation in new:
                        bisect.insort(times,(observation.state_us,len(observations)));observations.append(observation)
                    contexts.extend(current);decisions.extend([event['decision_us']]*len(current))
                    event_reports.append(dict(event_id=event['event_id'],decision_us=event['decision_us'],new_rows=len(current)))
                assert len(observations)==len(contexts)==len(values)==len(normalized)
                n=len(observations);indices=np.full((n,9),-1,dtype=np.int64);lengths=np.zeros(n,dtype=np.int64)
                for i,context in enumerate(contexts):
                    assert context.indices[-1]==i
                    lengths[i]=len(context.indices);indices[i,:len(context.indices)]=context.indices
                stem=f'delay{delay}-sequence-{sequence}'
                data=out/(stem+'.npz')
                with data.open('xb') as stream:
                    np.savez_compressed(stream,features=np.asarray([o.features for o in observations],dtype=np.float64).reshape(n,203),
                        mean=np.asarray([o.mean for o in observations],dtype=np.float64).reshape(n,9),
                        covariance=np.asarray([o.covariance for o in observations],dtype=np.float64).reshape(n,9,9),
                        source=np.asarray([o.node.source_id for o in observations],dtype=np.int64),
                        information_us=np.asarray([o.node.information_us for o in observations],dtype=np.int64),
                        arrival_us=np.asarray([o.node.arrival_us for o in observations],dtype=np.int64),
                        state_us=np.asarray([o.state_us for o in observations],dtype=np.int64),
                        contexts=indices,lengths=lengths,decision_us=np.asarray(decisions,dtype=np.int64))
                scores=out/(stem+'.jsonl.gz')
                with open_scores_writer(scores) as stream:
                    for i,(logits,probability) in enumerate(zip(values,normalized)):
                        stream.write(json.dumps(dict(row=i,context_indices=indices[i,:lengths[i]].tolist(),
                            logits=logits.tolist(),actual_scorer_log_probabilities=probability.tolist()),allow_nan=False)+'\n')
                report['cases'].append(dict(sequence_id=sequence,delay_us=delay,rows=n,events=event_reports,
                    inputs=dict(path=data.name,sha256=sha(data)),scores=score_metadata(scores),
                    elapsed_seconds=time.monotonic()-started))
                save();print(json.dumps(dict(stage='native_cache_CUDA_scorer_qualification',rank=rank,
                    sequence_id=sequence,delay_us=delay,events=len(selected),rows=n)),flush=True)
        assert len(report['cases'])==len(assigned)*3
        report.update(completed=True,peak_GPU_tensor_bytes=torch.cuda.max_memory_allocated(rank))
        save()
    except BaseException as error:
        report.update(completed=False,failed_stage=stage,error_type=type(error).__name__,error=str(error))
        save();raise
from scorer_storage import open_scores_writer, score_metadata

