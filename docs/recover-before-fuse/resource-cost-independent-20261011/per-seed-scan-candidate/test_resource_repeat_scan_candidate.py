"""Synthetic-only complete nominal cache, three-seed scan and independent freeze."""
import json,os,sys,hashlib,runpy
import pytest
from dataclasses import asdict
from pathlib import Path
from test_paper_pipeline import native_frame
import importlib.util
import numpy as np
_spec=importlib.util.spec_from_file_location('world_BEV_scan',Path(__file__).with_name('scan_paper_resources_world_BEV.py'))
_scan=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_scan)
plan_scan,run_scan,freeze_scan=_scan.plan_scan,_scan.run_scan,_scan.freeze_scan
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol,SEEDS
from transvision.models.event_track_v2x.detection_cache_v2 import canonical,sha_file
from transvision.models.event_track_v2x.paper_native_cache import write_native_cache,NativePaperCache
from transvision.models.event_track_v2x.paper_runtime import default_configuration
from transvision.models.event_track_v2x.forest_cache_stream import CacheDelivery
from transvision.models.event_track_v2x.tracking_v2 import physical_world
from transvision.models.event_track_v2x.paper_nominal_admission import validate
from transvision.models.event_track_v2x.paper_evaluation_policy import vehicle_binding,VEHICLE_PROTOCOL,NATIVE_VEHICLE_SELECTION

def test_complete_nominal_per_seed_scan(tmp_path):
    def asset(name,value):
        p=tmp_path/name;p.write_bytes(canonical(value));return dict(path=str(p),sha256=sha_file(p))
    protocol=asdict(PaperProtocol('v2v4real','train',evaluation_class='vehicle'))
    mapping=[dict(sequence_id=s,frame_id='000000',frame_index=0) for s in ('0003','0007')]
    clock=dict(protocol_id='v2v4real-nominal-10hz-formal-v1',period_us=100000,measured=False,mapping=mapping,mapping_sha256=hashlib.sha256(canonical(mapping)).hexdigest())
    clock_bind=asset('clock.json',clock)
    projection=tmp_path/'projection.jsonl';projection.write_bytes(b''.join(canonical(dict(sequence_id=s,frame_key='000000',frame_ordinal=0,cav_id='0'))+b'\n' for s in ('0003','0007')))
    formal=asset('formal.json',dict(protocol_id=clock['protocol_id'],dataset='v2v4real',nominal_rate_hz=10,period_us=100000,measured=False,communication_delay_kind='artificially_injected',remote_delay_conditions_us=[0,100000,200000],deadline_us=100000,max_age_us=100000,candidate_protocol='rbf-all-class-top64-v1',split_policy=dict(development='official_train',final_evaluation='official_test')))
    admission=asset('admission.json',dict(formal_config=formal,source_clock=clock_bind,mapping=clock_bind,projection=dict(path=str(projection),sha256=sha_file(projection))))
    cfg=default_configuration('geometry');cfg['nominal_schedule']=dict(remote_delay_us=0,deadline_us=100000,max_age_us=100000)
    inputs={}
    for seed in SEEDS:
        root=tmp_path/f'cache{seed}'
        frames=[native_frame(1,sequence_id=s,frame_id='000000',dataset_split='train',box_reference_timestamp_us=0,source_image_timestamp_us=0) for s in ('0003','0007')]
        digest=write_native_cache(root,frames,split='train',producer=dict(**vehicle_binding(),fit_split='train',seed=seed,clock_sha256=clock_bind['sha256'],projection_frames_sha256=sha_file(projection)),fixture=True)
        cache=NativePaperCache(root,digest);events=[];gt=[]
        for seq in ('0003','0007'):
            entry,metadata=next(v for k,v in cache.index.items() if k[0]==seq);entry=json.loads(entry);metadata=json.loads(metadata)
            delivery=CacheDelivery(seq,'vehicle-side','000000',0,entry['frame_sha256']);frame=cache.load_arrived(delivery,100000);means,_=physical_world(frame,[0],0)
            events.append(dict(sequence_id=seq,frame_id='000000',reference_us=0,decision_us=100000,event_id='e',deliveries=[asdict(delivery)]))
            gt.append(dict(sequence_id=seq,frame_id='000000',box_reference_timestamp_us=0,ego_translation_world=metadata['lidar_to_world_translation'],objects=[dict(track_id='synthetic',class_label='vehicle',raw_class='Truck',mean=means[0].tolist())]))
        for record in gt:
            pose=np.eye(4);pose[:3,3]=record['ego_translation_world']
            record['source_to_world']=pose.tolist();record['world_to_ego_affine']=np.linalg.inv(pose).tolist()
        validate(cache,events,cfg,admission['path'],admission['sha256'])
        schedule=tmp_path/f'schedule{seed}.jsonl';schedule.write_bytes(b''.join(canonical(e)+b'\n' for e in events))
        g=tmp_path/f'gt{seed}.jsonl';g.write_bytes(b''.join(canonical(v)+b'\n' for v in gt))
        inputs[str(seed)]=dict(cache_manifest=dict(path=str(root/'manifest.json'),sha256=digest),schedule=dict(path=str(schedule),sha256=sha_file(schedule)),gt_manifest=asset(f'gt-manifest{seed}.json',dict(kind='rbf_paper_evaluation_gt_v1',evaluation_protocol=VEHICLE_PROTOCOL,native_label_source=NATIVE_VEHICLE_SELECTION,protocol=protocol,fixture=True,ground_truth=dict(path=g.name,sha256=sha_file(g)),roi=dict(kind='ego_xy_rectangle',bounds_xy=[-100.,-40.,100.,40.],pose_adapter='original_affine_inverse_v1'),sequence_clusters={'0003':'a','0007':'b'},frames=2)),nominal_admission=admission)
    spec=dict(protocol=protocol,fixture=True,seeds=list(SEEDS),objective='HOTA',constraints=dict(peak_rss_bytes=1e12),seed_inputs=inputs,environment_lock=asset('environment.json',dict(fixture=True)),candidates=[dict(name='geometry',configuration=asset('geometry.json',cfg))])
    plan_scan(spec,tmp_path/'plan');p=tmp_path/'plan/plan.json'
    run_scan(p,sha_file(p),tmp_path/'run',python=sys.executable,evaluator_python=os.environ['RBF_EVALUATOR_PYTHON'],timeout=120)
    result=freeze_scan(p,sha_file(p),tmp_path/'run',sha_file(tmp_path/'run/receipt.json'),tmp_path/'freeze')
    assert not result['paper_results_verified']

    repeat_module=runpy.run_path(str(Path(__file__).with_name('resource_repeat_bindings.py')))
    measurement, repeat_bindings=repeat_module['expand_measurement_repeats'](dict(spec,measurement_only=True,constraints={}))
    assert len(repeat_bindings)==9
    plan_scan(measurement,tmp_path/'measurement-plan')
    mp=tmp_path/'measurement-plan/plan.json'
    measured=run_scan(mp,sha_file(mp),tmp_path/'measurement-run',python=sys.executable,evaluator_python=os.environ['RBF_EVALUATOR_PYTHON'],timeout=120)
    assert len(measured['jobs'])==9
    assert {row['id'] for row in measured['jobs']}=={row['job_id'] for row in repeat_bindings}
    with pytest.raises(ValueError,match='measurement-only scan cannot freeze an optimum'):
        freeze_scan(mp,sha_file(mp),tmp_path/'measurement-run',sha_file(tmp_path/'measurement-run/receipt.json'),tmp_path/'measurement-freeze')
    assert not (tmp_path/'measurement-freeze').exists()
    trial=tmp_path/'run/geometry-2027/replay/plan.json'
    altered=json.loads(trial.read_bytes())
    altered['model_binding']['nominal_schedule_binding']['admission_sha256']='0'*64
    trial.write_bytes(canonical(altered))
    receipt_path=tmp_path/'run/receipt.json'
    receipt=json.loads(receipt_path.read_bytes())
    for evidence in receipt['jobs']:
        if evidence['id']=='geometry-2027':
            evidence['files']['replay/plan.json']=sha_file(trial)
    receipt_path.write_bytes(canonical(receipt))
    with pytest.raises(ValueError,match='nominal admission/cache binding differs'):
        freeze_scan(p,sha_file(p),tmp_path/'run',sha_file(receipt_path),tmp_path/'tampered-freeze')
    assert not (tmp_path/'tampered-freeze').exists()
