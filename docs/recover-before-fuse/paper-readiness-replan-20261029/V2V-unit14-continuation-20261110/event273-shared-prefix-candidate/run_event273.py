"""Execute exactly one unit 14 event on a freshly materialized, isolated checkpoint."""
import argparse
from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

from preflight import BUDGET, LINE, bind, read, sha, target


def save(path,record):
    with path.open('x') as stream:
        json.dump(record,stream,indent=2)


def run(args):
    selected,head,history=bind(args.template,args.reopen)
    from single_event_common import require
    from run_single_event import verify_inputs, old_event_digest
    from verify_reopen import main as convert_validated_copy
    contract=read(args.template/'single-event-contract.json')
    assert contract['original_database']==read(args.reopen/'verified-input.json')['sqlite']
    assert args.runtime.resolve()==(args.reopen/'runtime').resolve()
    require(sys.platform == 'linux' and list(sys.version_info[:2]) == contract['python_major_minor'],
            'original Linux Python environment required')
    require(not sys.flags.optimize, 'assertions must not be disabled')
    require(all(os.environ.get(k) == v for k, v in contract['original_environment'].items()),
            'original numeric environment differs')
    versions = {name: importlib.metadata.version(name) for name in contract['dependency_pins']}
    require(versions == contract['dependency_pins'], 'original dependency versions differ')
    root, base, events, event, case = verify_inputs(args, contract)
    sys.path.insert(0, str(root))
    import torch
    require(torch.__version__ == contract['torch_version'] and torch.version.cuda == contract['cuda_version'],
            'original Torch/CUDA version differs')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 4, 'four-card original CUDA admission required')
    from transvision.models.event_track_v2x.paper_native_cache import NativePaperCache
    from transvision.models.event_track_v2x.paper_protocol import PaperProtocol
    from transvision.models.event_track_v2x.paper_nominal_admission import validate
    from transvision.models.event_track_v2x.paper_evaluation_policy import require_vehicle_binding
    from transvision.models.event_track_v2x.forest_training_checkpoint import load_identity_checkpoint
    from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig
    from transvision.models.event_track_v2x.forest_training_data import frozen_cache_identity
    from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker
    from transvision.models.event_track_v2x.persistent_cache_stream import PersistentForestCacheStream
    from transvision.models.event_track_v2x.forest_cache_stream import CacheDelivery

    unit = contract['unit']
    config = json.loads((base / case['configuration']).read_bytes())
    require(config['allocation'] == 'bound' and config.get('history_features', True), 'method differs')
    cache = NativePaperCache(base / 'cache', unit['cache_manifest_sha256'])
    producer = json.loads(cache.manifest_json)
    require(not producer.get('fixture', False), 'fixture cache forbidden')
    require_vehicle_binding(producer['producer'])
    nominal = validate(cache, events, config, base / case['nominal_admission'],
                       case['original_bindings']['nominal_admission']['sha256'])
    protocol = PaperProtocol('v2v4real', 'official_test', evaluation_class='vehicle')
    require(config['state']['candidate_protocol'] == protocol.candidates and producer['split'] == protocol.split,
            'original protocol differs')
    scorer, checkpoint = load_identity_checkpoint(base / 'checkpoint', unit['checkpoint_sha256'],
                config=PaperForestTrackingConfig(**config['state']), device=contract['device'])
    require(checkpoint['dataset'] == 'v2v4real' and checkpoint['seed'] == 1337 and checkpoint['fixture'] is False,
            'checkpoint provenance differs')
    require(checkpoint['frozen_cache_identity'] == frozen_cache_identity(cache), 'checkpoint/cache differs')
    require(scorer.options.get('history_enabled', True) == config.get('history_features', True), 'history method differs')
    for index in range(4):
        with torch.cuda.device(index):
            assert (torch.tensor([2.,3.],device=f'cuda:{index}')**2).sum().item()==13
    cards=[torch.cuda.get_device_name(i) for i in range(4)]
    lines=(base/case['schedule']).read_bytes().splitlines(keepends=True)
    _,event=target(lines,contract,selected)
    assert not args.output.exists()
    args.output.mkdir(parents=False)
    out=args.output
    copy=out/'diagnostic-copy.sqlite'
    before=read(args.reopen/'runtime-reopen.json')
    assert before['budget']==BUDGET and before['events_preserved']==273
    expected=contract['original_database_head']['meta']
    try:
        convert_validated_copy(args.database.resolve(),copy.resolve())
        from shared_retired_prefix_tracker import SharedRetiredPrefixTracker
        tracker=SharedRetiredPrefixTracker.open(copy,expected_prediction_sha256=expected['state']['prediction_sha256'],
                                               expected_database_sha256=sha(copy))
        try:
            assert json.loads(json.dumps(asdict(tracker.config)))==expected['config']
            assert tracker._prefix_ledger()==before['ledger']
            assert tracker._storage_counts()==(before['ledger']['physical_prefix_records'],before['frontier'])
            assert history(tracker.db)==contract['verified_history_sha256']
            unit_ids=[(events[i]['event_id'],) for i in unit['event_indices']]
            assert tracker.db.execute('SELECT event_id FROM events ORDER BY ordinal').fetchall()==unit_ids[:273]
            origin=min(json.loads(metadata)['box_reference_timestamp_us'] for key,(_,metadata) in cache.index.items() if key[0]==unit['sequence_id'])
            stream=PersistentForestCacheStream(cache,tracker,scorer,origin_us=origin)
            assert stream.configuration_sha256==expected['cache_binding'] and stream.scoring.binding==expected['scorer_binding']
            save(out/'transaction-start.json',dict(ordinal=273,event_id=event['event_id'],event_line_sha256=LINE,
                                                    budget=BUDGET,cards=cards,permitted_event_calls=1))
            started=time.monotonic()
            with torch.inference_mode():
                result=stream.step([CacheDelivery(**item) for item in event['deliveries']],
                                  **{key:event[key] for key in ('frame_id','reference_us','decision_us','event_id')})
            elapsed=time.monotonic()-started
            assert not tracker.db.in_transaction
            assert old_event_digest(tracker.db,273)==contract['verified_history_sha256']
            assert tracker.db.execute('SELECT event_id FROM events ORDER BY ordinal').fetchall()==unit_ids[:274]
            pred,raw_audit=tracker.db.execute('SELECT prediction,audit FROM events WHERE ordinal=273').fetchone()
            assert pred==result.prediction_json and raw_audit==result.tracking_audit_json
            audit=json.loads(raw_audit)
            ledger=tracker._prefix_ledger()
            assert ledger==audit['prefix_storage_accounting']
            assert ledger['physical_prefix_records']==audit['total_prefix_nodes']<=BUDGET['prefix']
            assert audit['total_frontier']<=BUDGET['frontier'] and 0<=audit['state_updates']<=BUDGET['replay_operations']
            (out/'prediction.json').write_bytes(pred)
            (out/'audit.json').write_bytes(raw_audit)
            terminal=dict(ordinal=273,event_id=event['event_id'],committed_events=274,historical_events_verified=273,
                          historical_sha256=contract['verified_history_sha256'],checkpoint_before=contract['original_database'],
                          ledger=ledger,frontier=audit['total_frontier'],state_updates=audit['state_updates'],
                          elapsed_seconds=elapsed,card_names=cards,budget=BUDGET,complete_unit_accepted=False)
        finally:
            tracker.close()
    finally:
        assert sha(args.database)==contract['original_database']['sha256']
    terminal['post_event_sqlite_sha256']=sha(copy)
    save(out/'terminal.json',terminal)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('template','reopen','database','runtime','runtime-manifest','inputs','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--execute-one-event',action='store_true',required=True)
    run(parser.parse_args())
