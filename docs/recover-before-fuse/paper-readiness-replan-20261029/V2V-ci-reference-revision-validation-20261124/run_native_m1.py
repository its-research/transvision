"""Native M1 controls with immutable detector calibration and causal deliveries."""
import json,sys
from pathlib import Path
from dataclasses import asdict
import numpy as np
from tools.event_track_v2x.run_paper_pair_baselines import run
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache, NativeDetectionFrame
from transvision.models.event_track_v2x.paper_pair_baselines import NATIVE_SCORE_ABSOLUTE, NATIVE_SCORE_ULPS, load_assets
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol,PAPER
from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
from transvision.models.event_track_v2x.detection_cache_v2 import sha_file
from transvision.models.event_track_v2x.tracking_v2 import TrackingConfigV2

def main(group,root):
    specs=json.loads((root/'inputs.json').read_text());r=specs[group]
    cache=NativePaperCache(root/r['cache'],r['cache_sha256'])
    calpath=root/r['calibration'];assert sha_file(calpath)==r['calibration_sha256']
    receipt=root/r['receipt'];assert sha_file(receipt)==r['receipt_sha256']
    proof=json.loads(receipt.read_text())
    assert proof['calibration_sha256']==r['calibration_sha256'] and proof['official_test_used'] is False
    cal=json.loads(calpath.read_text());assert cal['fit_split']=='train'
    producer=frozen_cache_identity(cache);assert producer['calibration_sha256']==r['calibration_sha256']
    from transvision.models.event_track_v2x.paper_calibration import ExistenceCalibration
    calibration = ExistenceCalibration(**cal)
    total = exact = 0
    max_absolute = max_ulp = independent_max_ulp = 0.
    for index, entry in enumerate(json.loads(cache.manifest_json)['frames'], 1):
        frame = NativeDetectionFrame.load(cache.root, entry)
        if frame.count:
            expected = calibration.apply(frame.raw_scores)
            error = np.abs(expected - frame.scores)
            p = np.clip(frame.raw_scores.astype(np.float64), 1e-7, 1 - 1e-7)
            independent = 1 / (1 + np.exp(-(calibration.slope * (np.log(p) - np.log1p(-p)) + calibration.intercept)))
            max_absolute = max(max_absolute, float(error.max()))
            max_ulp = max(max_ulp, float(np.max(error / np.spacing(expected))))
            independent_max_ulp = max(independent_max_ulp, float(np.max(np.abs(independent - frame.scores) / np.spacing(independent))))
            exact += int(np.count_nonzero(error == 0))
            total += frame.count
        if index % 500 == 0:
            print('M1_CALIBRATION_STEP', group, index, len(cache.index), max_ulp, independent_max_ulp, flush=True)
    print('M1_CALIBRATION_READBACK', group, len(cache.index), total, exact, max_absolute, max_ulp, independent_max_ulp, flush=True)
    assert max(max_ulp, independent_max_ulp) <= NATIVE_SCORE_ULPS and max_absolute <= NATIVE_SCORE_ABSOLUTE
    schedule=root/r['schedule'];assert sha_file(schedule)==r['schedule_sha256']
    events=[json.loads(l) for l in schedule.read_text().splitlines()]
    first={}
    for event in events:first.setdefault(event['sequence_id'],event['event_id'])
    missing=[e for e in events if len(e['deliveries'])==1]
    assert len(first)==9 and len(events)==1993 and len(missing) in (0,9)
    assert all(e['event_id']==first[e['sequence_id']] and e['deliveries'][0]['side']=='vehicle-side' for e in missing)
    print('M1_SCHEDULE_GATE',group,'events',len(events),'single_source_start_events',len(missing),flush=True)
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    model, fitted, binding = load_assets(None, None, calpath, r['calibration_sha256'], cache=cache,
                                         protocol=protocol, fixture=False, method='M1',
                                         calibration_receipt=receipt, calibration_receipt_sha256=r['receipt_sha256'])
    binding.update(cohort=group, native_calibration_readback=dict(
        frames=len(cache.index), detections=total, exact=exact, max_ulp=max_ulp,
        independent_max_ulp=independent_max_ulp, max_absolute=max_absolute))
    result = run(cache, events, root / f'output-{group}', protocol=protocol,
                 configuration=dict(method='M1', tracking=asdict(TrackingConfigV2())),
                 model=model, calibration=fitted, binding=binding, fixture=False)
    print('M1_COMPLETE',group,result['completed_events'],flush=True)
if __name__=='__main__':main(int(sys.argv[1]),Path(sys.argv[2]))
