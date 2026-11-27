"""Authorized one-call diagnostic on a new copy of the original committed DB.

No full replay, repaired operator, changed budget, or numerical acceptance is
implemented here. An expected storage-guard exception is diagnostic evidence,
never an accepted experiment. Original database bytes must remain unchanged.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

# -I deliberately excludes cwd; only this hash-bound sibling directory is added.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capacity_observer import CapacityObserver
from single_event_common import (canonical, database_head, record, relative_file, require,
                                 selected_event, sha, verify, verify_authorization, verify_trace)


def write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value) + b'\n')


def verify_inputs(args, contract):
    root = Path(args.runtime).resolve()
    for name, pin in contract['runtime_sources'].items():
        verify(relative_file(root, name), pin)
    verify(args.runtime_manifest, contract['actual_runtime_manifest'])
    require(json.loads(Path(args.runtime_manifest).read_bytes())['sources'] == contract['runtime_sources'],
            'runtime source manifest differs')
    base = Path(args.inputs).resolve()
    for name, pin in contract['input_members'].items():
        verify(relative_file(base, name), pin)
    for pin in contract['nominal_assets']:
        verify(pin['path'], pin)
    verify(args.database, contract['original_database'])
    require(database_head(args.database) == contract['original_database_head'], 'original DB head differs')
    case = json.loads((base / 'deployment-plan.json').read_bytes())['cases'][0]
    require(case == contract['original_case'], 'original deployment case differs')
    events, event = selected_event((base / case['schedule']).read_bytes().splitlines(keepends=True),
                                   contract['unit'], contract['event_ordinal'])
    require(event == contract['event'], 'single diagnostic event differs')
    return root, base, events, event, case


def execute(args, contract, out):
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
    copy = out / 'diagnostic-copy.sqlite'
    with Path(args.database).open('rb') as source, copy.open('xb') as target:
        shutil.copyfileobj(source, target, 1024 * 1024)
    verify(copy, contract['original_database'])
    tracker = None
    try:
        tracker = ExclusiveCompletionTracker.open(copy,
            expected_prediction_sha256=contract['original_database_head']['meta']['state']['prediction_sha256'],
            expected_database_sha256=contract['original_database']['sha256'])
        require(canonical(asdict(tracker.config)) == canonical(contract['original_database_head']['meta']['config']), 'resumed budget differs')
        origin = min(json.loads(metadata)['box_reference_timestamp_us']
                     for key, (_, metadata) in cache.index.items() if key[0] == unit['sequence_id'])
        stream = PersistentForestCacheStream(cache, tracker, scorer, origin_us=origin)
        require(stream.configuration_sha256 == contract['original_database_head']['meta']['cache_binding'] and
                stream.scoring.binding == contract['original_database_head']['meta']['scorer_binding'],
                'resumed cache/scorer binding differs')
        require(tracker.db.execute('SELECT 1 FROM events WHERE event_id=?', (event['event_id'],)).fetchone() is None,
                'diagnostic event already committed')
        write(out / 'admission.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
            contract_sha256=args.contract_sha256, source_head=contract['original_database_head'],
            nominal_binding=nominal, dependency_versions=versions, original_resume_binding_passed=True,
            device=contract['device'], original_budget_unchanged=True, independent_numeric_accepted=False))
        observer = CapacityObserver(tracker, out / 'capacity-trace.jsonl',
                                    root / 'transvision/models/event_track_v2x')
        error = None
        write(out / 'transaction-start.json', dict(at_epoch=time.time(), event=event,
              ordinal=272, process_CPU_seconds=time.process_time(), maximum_event_calls=1))
        started, cpu_started = time.perf_counter(), time.process_time()
        try:
            with observer, torch.inference_mode():
                result = stream.step([CacheDelivery(**d) for d in event['deliveries']],
                    **{k:event[k] for k in ('frame_id','reference_us','decision_us','event_id')})
            (out / 'unexpected-committed-prediction.json').write_bytes(result.prediction_json)
            (out / 'unexpected-committed-audit.json').write_bytes(result.tracking_audit_json)
        except BaseException as exc:
            error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
            write(out / 'transaction-exception.json', error)
        elapsed, cpu = time.perf_counter() - started, time.process_time() - cpu_started
        require(observer.complete_observation, 'observer incomplete; no cause conclusion permitted')
        rows = [json.loads(line) for line in (out / 'capacity-trace.jsonl').read_bytes().splitlines()]
        observation = verify_trace(rows, event['event_id'])
        require(not tracker.db.in_transaction, 'transaction still open after original method return')
        tracker.close(); tracker = None
        after = database_head(copy)
        if error:
            require(after == contract['original_database_head'], 'failed transaction changed committed head')
        expected_error = bool(error and error['type'] == 'ValueError' and error['message'] ==
                              'shared component prefix/frontier capacity exhausted; transaction not committed')
        if expected_error:
            require(observation['measured_prefix_overflow'] or observation['measured_frontier_overflow'],
                    'storage exception lacks complete pre-rollback overflow measurement')
        return dict(status='expected_capacity_exception_observed' if expected_error else
                    'other_exception_observed' if error else 'unexpected_transaction_committed',
            event_id=event['event_id'], event_ordinal=272, event_calls=1, exception=error,
            transaction_wall_seconds=elapsed, transaction_CPU_seconds=cpu,
            observed_capacity=observation, post_transaction_head=after,
            diagnostic_copy=record(copy), source_preserved=True, original_budget_unchanged=True,
            failed_transaction_reproduced=expected_error, full_sequence_retry=False,
            independent_numeric_accepted=False, full81_accepted=False, automatic_retry=False)
    finally:
        if tracker is not None:
            tracker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'runtime-manifest', 'inputs', 'database', 'contract', 'contract-sha256',
                 'authorization', 'output', 'attempt-marker'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--execute-one-authorized-transaction', action='store_true', required=True)
    args = parser.parse_args()
    require(sha(args.contract) == args.contract_sha256, 'contract identity differs')
    contract = json.loads(Path(args.contract).read_bytes())
    require(contract['maximum_event_calls'] == 1 and contract['event_ordinal'] == 272
            and contract['automatic_retry'] is False, 'diagnostic scope differs')
    verify_authorization(json.loads(Path(args.authorization).read_bytes()), args.contract_sha256)
    out = Path(args.output).absolute()
    require(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 'new independent output required')
    write(args.attempt_marker, dict(at=datetime.datetime.now().astimezone().isoformat(),
                                  contract_sha256=args.contract_sha256, automatic_retry=False))
    out.mkdir(parents=True)
    started = time.perf_counter()
    result = None
    try:
        result = execute(args, contract, out)
    except BaseException as error:
        result = dict(status='diagnostic_failed', error_type=type(error).__name__, error=str(error),
                      traceback=traceback.format_exc(), independent_numeric_accepted=False, automatic_retry=False)
    finally:
        try:
            verify(args.database, contract['original_database'])
            require(database_head(args.database) == contract['original_database_head'], 'original DB changed')
            for name, pin in contract['runtime_sources'].items():
                verify(relative_file(args.runtime, name), pin)
            result['original_source_and_database_unchanged'] = True
        except BaseException as error:
            result['status'] = 'diagnostic_failed'
            result['preservation_error'] = str(error)
            result['original_source_and_database_unchanged'] = False
        result.update(finished_at=datetime.datetime.now().astimezone().isoformat(),
                      attempt_wall_seconds=time.perf_counter() - started, contract_sha256=args.contract_sha256)
        write(out / 'terminal.json', result)
        write(out / 'files.json', {str(p.relative_to(out)):record(p) for p in sorted(out.rglob('*')) if p.is_file()})
        print(json.dumps(result, sort_keys=True), flush=True)
    if result['status'] != 'expected_capacity_exception_observed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
