"""Compose full explicit bound-run candidates from existing qualified inputs.

Only metadata, original configuration objects and original nominal validators
are used. No cache arrays, weights, neural forward or tracker replay execute.
"""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
BRIDGE=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    sys.path.insert(0,str(REPO))
    sys.path.extend([
        '/Volumes/Data/test/recover-before-fuse/runtimes/teacher-L40-continuation-software-tests-20261008T0010/lib/python3.12/site-packages',
        '/Users/lbin/.local/share/clearml/venv/lib/python3.12/site-packages'])
    from transvision.models.event_track_v2x.exclusive_paper_runtime import default_configuration
    from transvision.models.event_track_v2x.forest_training_data import row_protocol,frozen_cache_identity
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
    from transvision.models.event_track_v2x.forest_training_checkpoint import SCORING_SOURCES
    from transvision.models.event_track_v2x.paper_nominal_admission import validate
    from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding
    output=HERE/'bound-run-composition-20261021'
    assert output.is_dir() and not (output/'composed-runs.json').exists()
    readback=json.loads((output/'checkpoint-live-byte-readback.json').read_text())
    base=default_configuration(allocation='bound')
    assert base==json.loads((HERE/'exclusive-bound-original-default-candidate.json').read_text())
    sources={str(REPO/'transvision/models/event_track_v2x'/name):sha(REPO/'transvision/models/event_track_v2x'/name)
             for name in SCORING_SOURCES}
    rows=[];metadata_bindings=[];negative=[];inputs={}
    def pin(path):
        path=Path(path).absolute()
        assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
        inputs[str(path)]=sha(path)
        return dict(path=str(path),sha256=inputs[str(path)])
    for seed in (1337,2027,3407):
        checkpoint=output/f'checkpoint-seed{seed}.json'
        registered=next(r for r in readback['checkpoints'] if r['seed']==seed)
        assert sha(checkpoint)==registered['sha256']
        ck=json.loads(checkpoint.read_text())
        assert ck['row_protocol']==row_protocol(PaperForestTrackingConfig(**base['state']))
        assert ck['weights']['sha256']==registered['weights_sha256']
        for source,digest in sources.items():
            assert ck['source_sha256'][str(Path(source).relative_to(REPO))]==digest
        nominal_root=HERE if seed==1337 else HERE/f'seed{seed}-nominal'
        schedules=json.loads((nominal_root/'schedule-candidates.json').read_text())
        pin(nominal_root/'schedule-candidates.json');pin(checkpoint)
        for split in ('train','official_test'):
            root=BRIDGE/f'{split}-seed{seed}'/'cache'
            manifest_path=root/'manifest.json';mb=manifest_path.read_bytes();manifest=json.loads(mb)
            assert manifest['split']==split and manifest['dataset']=='v2v4real' and manifest['gt_in_cache'] is False
            require_vehicle_binding(manifest['producer'])
            cache=SimpleNamespace(manifest_json=mb,manifest_sha256=sha(manifest_path),index={})
            for frame in manifest['frames']:
                record=frame['metadata'];relative=Path(record['path'])
                assert not relative.is_absolute() and len(relative.parts)==1
                path=root/relative;raw=path.read_bytes()
                assert len(raw)==record['bytes'] and sha(path)==record['sha256']
                meta=json.loads(raw);key=(meta['sequence_id'],meta['side'],meta['frame_id'])
                assert key not in cache.index and meta['dataset_split']==split
                cache.index[key]=(json.dumps(frame),raw)
                pin(path)
            assert len(cache.index)==manifest['frame_count']
            assert sorted({k[0] for k in cache.index})==manifest['sequences']
            assert len(manifest['sequences'])==(32 if split=='train' else 9)
            identity=frozen_cache_identity(cache)
            assert identity==ck['frozen_cache_identity']
            manifest_pin=pin(manifest_path)
            admission=nominal_root/f'{split}-seed{seed}-nominal-admission.json'
            admission_pin=pin(admission)
            for record in json.loads(admission.read_text()).values():
                assert pin(record['path'])['sha256']==record['sha256']
            metadata_bindings.append(dict(seed=seed,split=split,cache_manifest=manifest_pin,
                frames=len(cache.index),sequences=len(manifest['sequences']),checkpoint_sha256=sha(checkpoint),
                checkpoint_row_protocol_matches=True,frozen_cache_identity=identity,
                explicit_native_vehicle_binding_passed=True))
            candidates=[r for r in schedules['outputs'] if r['split']==split]
            assert len(candidates)==3 and {r['cav1_injected_delay_us'] for r in candidates}=={0,100000,200000}
            for schedule in candidates:
                schedule_pin=pin(schedule['path']);assert schedule_pin['sha256']==schedule['sha256']
                events=[json.loads(line) for line in Path(schedule['path']).read_bytes().splitlines()]
                assert len(events)==schedule['events']==(7105 if split=='train' else 1993)
                config=copy.deepcopy(base)
                config['nominal_schedule']=dict(remote_delay_us=schedule['cav1_injected_delay_us'],deadline_us=100000,max_age_us=100000)
                assert {k:v for k,v in config.items() if k!='nominal_schedule'}==base
                binding=validate(cache,events,config,str(admission),admission_pin['sha256'])
                try:validate(cache,events[:-1],config,str(admission),admission_pin['sha256'])
                except ValueError:negative.append(dict(seed=seed,split=split,delay_us=schedule['cav1_injected_delay_us'],missing_last_event_rejected=True))
                else:raise AssertionError('Partial schedule accepted')
                name=f'{split}-seed{seed}-delay{schedule["cav1_injected_delay_us"]}us-bound-configuration.json'
                target=output/name
                with target.open('x') as stream:json.dump(config,stream,sort_keys=True,indent=2);stream.write('\n')
                rows.append(dict(seed=seed,split=split,configuration=pin(target),
                    original_tracker_state_and_limits_unchanged=True,checkpoint=pin(checkpoint),
                    checkpoint_task=registered['task_id'],cache_manifest=manifest_pin,schedule=schedule_pin,
                    nominal_admission=admission_pin,nominal_binding=binding,
                    events=len(events),sequences=len(manifest['sequences']),physical_GPU_contract=None,
                    actual_model_cache_forward_qualified=False,CUDA_branch_state_authorized=False,
                    full_replay_executed=False,scientific_acceptance=False))
                print(json.dumps(dict(stage='metadata_run_composed',seed=seed,split=split,
                                      delay_us=schedule['cav1_injected_delay_us'],events=len(events))),flush=True)
    # Include the actual imported configuration/nominal implementation, without
    # pretending this local metadata check qualified a Linux replay runtime.
    for module in tuple(sys.modules.values()):
        filename=getattr(module,'__file__',None)
        if filename and Path(filename).is_file() and Path(filename).is_relative_to(REPO):
            sources[str(Path(filename).absolute())]=sha(filename)
    assert all(sha(path)==digest for path,digest in inputs.items())
    assert len(rows)==18 and len(metadata_bindings)==6 and len(negative)==18
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        runs=rows,metadata_cohorts=metadata_bindings,negative_controls=negative,
        source_sha256=sources,input_sha256=inputs,builder_sha256=sha(Path(__file__)),
        actual_original_default_factory_used=True,only_nominal_schedule_fields_added=True,
        model_weights_loaded=False,neural_forward_executed=False,cache_arrays_rehashed=False,
        tracker_replay_executed=False,Linux_runtime_qualified=False,scientific_acceptance=False,
        scope='18 full explicit metadata-bound development candidates; not formal tracker configuration selection or experiment acceptance')
    (output/'composed-runs.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=18,seed_split_cohorts=6,partial_schedules_rejected=18,scientific_acceptance=False)))


if __name__=='__main__':main()
