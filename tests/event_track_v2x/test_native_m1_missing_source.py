"""M1 missing-source processing against an independent empty-observation control."""
from dataclasses import replace
import hashlib

import pytest
from test_source_mask_v2 import short_sequence
from test_tracking_v2 import FixedModel, calibration, frame
from transvision.models.event_track_v2x.detection_cache_v2 import ARRAYS, canonical
from transvision.models.event_track_v2x.paper_evaluation_policy import vehicle_binding
from transvision.models.event_track_v2x.paper_native_cache import NATIVE_FEATURE, NO_IMAGE, NativeDetectionFrame
from transvision.models.event_track_v2x.paper_pair_baselines import make_tracker
from transvision.models.event_track_v2x.paper_protocol import PAPER, PaperProtocol
from transvision.models.event_track_v2x.tracking_mechanisms_v2 import MechanismDiagnosticTrackerV2


def test_m1_missing_first_source_and_later_arrival():
    pairs=short_sequence()
    first=next(iter(pairs))
    vehicle,infrastructure=first
    seq=vehicle.metadata['sequence_id']
    origin=vehicle.metadata['box_reference_timestamp_us']
    a=MechanismDiagnosticTrackerV2(FixedModel(),calibration(),seq,origin,mode='M1')
    b=MechanismDiagnosticTrackerV2(FixedModel(),calibration(),seq,origin,mode='M1')
    empty=replace(infrastructure,**{k:getattr(infrastructure,k)[:0] for k in ARRAYS})
    x=a.step(vehicle,None)[0]
    y=b.step(vehicle,empty)[0]
    assert canonical(x['predictions'])==canonical(y['predictions'])
    assert x['source_available']==[True,False]
    assert x['source_cache_sha256'][1] is None
    assert x['selected_detections'][1]==0
    for v,i in list(short_sequence())[1:]:
        assert canonical(a.step(v,i)[0]['predictions'])==canonical(b.step(v,i)[0]['predictions'])


def test_other_methods_require_source():
    v,i=next(iter(short_sequence()))
    t=MechanismDiagnosticTrackerV2(FixedModel(),calibration(),v.metadata['sequence_id'],v.metadata['box_reference_timestamp_us'],mode='M0')
    with pytest.raises(TypeError):t.step(v,None)


def test_native_learned_ci_accepts_missing_opening_source():
    from test_tracking_v2 import frame
    from transvision.models.event_track_v2x.tracking_v2 import LearnedPairTrackerV2

    vehicle = frame()
    empty = frame('infrastructure-side', states=[])
    origin = vehicle.metadata['box_reference_timestamp_us']
    model = FixedModel()
    enabled = LearnedPairTrackerV2(model, calibration(), 'seq01', origin, allow_vehicle_only_start=True)
    control = LearnedPairTrackerV2(FixedModel(), calibration(), 'seq01', origin)
    actual, hypotheses = enabled.step(vehicle, None)
    expected, control_hypotheses = control.step(vehicle, empty)
    assert canonical(actual['predictions']) == canonical(expected['predictions'])
    assert hypotheses == control_hypotheses
    assert actual['source_cache_sha256'][1] is None
    assert actual['source_available'] == [True, False]
    assert model.inputs == []
    vehicle2 = frame(number=2, time_us=origin + 100_000)
    peer2 = frame('infrastructure-side', number=2, time_us=origin + 100_000)
    with pytest.raises(TypeError):
        enabled.step(vehicle2, None)
    assert canonical(enabled.step(vehicle2, peer2)[0]['predictions']) == canonical(control.step(vehicle2, peer2)[0]['predictions'])


@pytest.mark.parametrize('method', ('M0', 'M2', 'M3', 'M4'))
def test_native_ablation_missing_opening_matches_empty_control(method):
    def native_frame(*args, **kwargs):
        source = frame(*args, **kwargs)
        metadata = dict(source.metadata, dataset_split='official_test', feature_method=NATIVE_FEATURE, image_sha256=NO_IMAGE)
        return NativeDetectionFrame(canonical(metadata), **{key: getattr(source, key) for key in ARRAYS})

    vehicle = native_frame()
    vehicle2 = native_frame(number=2, time_us=1_100_000)
    road2 = native_frame('infrastructure-side', number=2, time_us=1_100_000)
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    binding = dict(vehicle_binding(), dataset='v2v4real', candidate_protocol=PAPER, fit_split='train',
                   calibration_sha256=vehicle.metadata['calibration_sha256'], native_vehicle_calibration=True,
                   native_calibration_parameters=dict(slope=1., intercept=0., fit_split='train', fit_groups=['train']))
    actual = make_tracker(method, FixedModel(), calibration(), 'seq01', 1_000_000, protocol=protocol, binding=binding)
    control = make_tracker(method, FixedModel(), calibration(), 'seq01', 1_000_000, protocol=protocol, binding=binding)
    prediction, association, diagnostics = actual.step(vehicle, None)
    expected, expected_association, expected_diagnostics = control.step(vehicle, native_frame('infrastructure-side', states=[]))
    assert prediction['predictions'] == expected['predictions']
    assert association == expected_association
    assert diagnostics['source_frame_ids'][1] is None
    assert prediction['source_cache_sha256'][1] is None
    assert actual.model.inputs == []
    for key in ('mode', 'kind', 'nodes', 'events', 'source_records', 'association_frame_sha256'):
        assert diagnostics[key] == expected_diagnostics[key]
    commit = diagnostics.pop('diagnostic_commit_sha256')
    assert commit == hashlib.sha256(canonical(diagnostics)).hexdigest()
    with pytest.raises(TypeError):
        actual.step(vehicle2, None)
    later, _, later_diagnostics = actual.step(vehicle2, road2)
    assert later['predictions'] == control.step(vehicle2, road2)[0]['predictions']
    assert later_diagnostics['previous_diagnostic_commit_sha256'] == commit
