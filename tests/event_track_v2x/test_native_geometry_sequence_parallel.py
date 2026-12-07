"""Synthetic geometry parity when a process handles more than one sequence."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from test_paper_pipeline import native_frame
from transvision.models.event_track_v2x.detection_cache_v2 import canonical, sha_file
from transvision.models.event_track_v2x.exclusive_paper_runtime import default_configuration
from transvision.models.event_track_v2x.forest_potentials import GeometryForestScorer
from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache, write_native_cache
from transvision.models.event_track_v2x.paper_protocol import PaperProtocol


def test_reused_sequence_worker_and_independent_readback(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    docs = (root/'docs/recover-before-fuse/paper-readiness-replan-20261029'
            /'V2V-ci-reference-revision-validation-20261124')
    monkeypatch.syspath_prepend(str(docs))
    from collect_native_m1 import verify_geometry_sequence_receipt
    from run_native_geometry import geometry_replay, native_ci
    from run_native_geometry_parallel import parallel_replay

    frames = []
    for i in range(2):
        for sequence in ('0003', '0007', '0009'):
            ref = 1_000_000 + i * 100_000
            frames.append(native_frame(1, sequence_id=sequence, frame_id=str(i),
                                       box_reference_timestamp_us=ref, source_image_timestamp_us=ref))
    directory = tmp_path/'cache'
    pin = write_native_cache(directory, frames, split='official_test', producer={'fit_split':'train'}, fixture=True)
    cache = NativePaperCache(directory, pin)
    schedule = []
    for frame in frames:
        meta = frame.metadata
        seq, frame_id, side = meta['sequence_id'], meta['frame_id'], meta['side']
        ref = meta['box_reference_timestamp_us']
        entry = json.loads(cache.index[seq,side,frame_id][0])
        delivery = dict(sequence_id=seq, frame_id=frame_id, side=side, arrival_us=ref,
                        frame_sha256=entry['frame_sha256'])
        schedule.append(dict(sequence_id=seq, frame_id=frame_id, event_id=f'{seq}:{frame_id}',
                             reference_us=ref, decision_us=ref+100_000, deliveries=[delivery]))

    configuration = dict(default_configuration(),method='geometry')
    binding = dict(cohort=0, sequence_process_limit=2, sequence_parallel_runner_sha256='1'*64,
                   sequence_assembler_sha256='2'*64)
    serial = tmp_path/'serial'
    with native_ci() as counts:
        reference = geometry_replay(cache,schedule,serial,protocol=PaperProtocol(
            'v2v4real','official_test',evaluation_class='vehicle'),configuration=configuration,
            scorer=GeometryForestScorer(),model_binding=binding,fixture=True)
    output = tmp_path/'parallel'
    result,shards = parallel_replay(cache,schedule,output,configuration,binding,2,fixture=True)
    assert max(Counter(row['pid'] for row in shards.values()).values())>=2
    assert reference['databases']==result['databases']
    for name in ('plan.json','predictions.jsonl','audit.jsonl'):
        assert (serial/name).read_bytes()==(output/name).read_bytes()
    plan = json.loads((output/'plan.json').read_bytes())
    budget = dict(affinity_cpus=8,cpu_max=['max 100000','800000 100000'],capacity=8,
                  active_cohorts=4,per_cohort=2)
    body = dict(cohort=0,events=len(schedule),budget=budget,sequences=shards,
                replay_receipt_sha256=sha_file(output/'receipt.json'),elapsed_seconds=1.)
    ci = dict(geometry_replay_receipt_sha256=body['replay_receipt_sha256'],**counts)
    receipt_path = output/'native-geometry-sequence-receipt.json'

    def inspect():
        receipt_path.write_bytes(canonical(body))
        ci['sequence_receipt_sha256']=sha_file(receipt_path)
        return verify_geometry_sequence_receipt(output,schedule,0,dict(binding,active_cohorts=4),plan,result,ci)

    assert sum(inspect()['sequence_events'].values())==len(schedule)
    forged = next(iter(shards.values()))
    forged['replay_receipt']['files']['audit.jsonl']='0'*64
    forged['replay_receipt_sha256']=hashlib.sha256(canonical(forged['replay_receipt'])).hexdigest()
    with pytest.raises(AssertionError):
        inspect()
