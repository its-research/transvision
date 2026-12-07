"""Independently verify native pair replay archives against the pinned schedules."""
import hashlib
import math
import json
from itertools import zip_longest
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request

ROOT = Path(__file__).resolve().parent


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download_verified(client, asset, destination):
    uri = urlsplit(asset['uri'])
    if (uri.scheme != 'http' or uri.netloc not in {'10.100.34.118:8081', '10.100.35.118:8081'}
            or not uri.path.startswith('/') or uri.query or uri.fragment):
        raise ValueError('unrecognized ClearML artifact origin')
    request = Request(uri.geturl(), headers={'Authorization': client.authorization, 'Accept-Encoding': 'identity'})
    digest = hashlib.sha256()
    done = 0
    expected = asset['content_size']
    if type(expected) is not int or expected <= 0:
        raise ValueError('positive registered archive size required')
    with client.opener.open(request, timeout=120) as source, destination.open('xb') as sink:
        while block := source.read(4 << 20):
            done += len(block)
            if done > expected:
                raise ValueError('archive exceeds registered size')
            digest.update(block)
            sink.write(block)
    if done != expected or digest.hexdigest() != asset['hash']:
        raise ValueError('ClearML archive size or digest differs')


def verify_archive(archive, schedule, cohort, prediction_destination, method="M1", geometry_pins=None, identity_pins=None):
    with TemporaryDirectory(dir=archive.parent) as temporary:
        root = Path(temporary)
        with tarfile.open(archive, mode='r|gz') as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                if member.isdir() and name.parts == ('output',):
                    continue
                if (not member.isfile() or len(name.parts) != 2 or name.parts[0] != 'output'
                        or name.name in ('..', '.')):
                    raise ValueError('unexpected replay archive member')
                with tar.extractfile(member) as source, (root / name.name).open('xb') as sink:
                    shutil.copyfileobj(source, sink, length=4 << 20)
        if method == 'geometry':
            return verify_geometry_files(root,schedule,cohort,prediction_destination,geometry_pins)
        if identity_pins is not None:
            return verify_tracking_files(root,schedule,cohort,prediction_destination,identity_pins,method)
        return verify_files(root, schedule, cohort, prediction_destination, method)


def copy_prediction(source, destination, sha256):
    if destination.exists():
        assert file_digest(destination)==sha256
        return
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        pending = Path(scratch) / 'predictions'
        with source.open('rb') as stream, pending.open('xb') as output:
            shutil.copyfileobj(stream, output, length=4<<20)
        if file_digest(pending) != sha256:
            raise ValueError('copied prediction digest differs from verified source')
        pending.replace(destination)


def verify_geometry_files(root, schedule, cohort, destination, pins):
    return verify_tracking_files(root,schedule,cohort,destination,pins,'geometry')


def verify_geometry_peak_measurements(receipt, shards):
    expected = {}
    full_scope = 'process_lifetime_not_isolated_method'
    tail_scope = 'final32_child_process_through_tracker_close'
    for sequence, shard in shards.items():
        raw = shard['replay_receipt']
        peak, scope = raw['peak_rss_native_units'], raw['peak_rss_scope']
        if type(peak) is not int or peak < 0 or scope not in (full_scope, tail_scope):
            raise ValueError('invalid sequence peak memory measurement')
        expected[sequence] = dict(peak_rss_native_units=peak, peak_rss_scope=scope)
    if receipt['peak_rss_native_units'] != max(item['peak_rss_native_units'] for item in expected.values()):
        raise ValueError('combined peak memory differs from sequence measurements')
    if all(item['peak_rss_scope'] == full_scope for item in expected.values()):
        if receipt['peak_rss_scope'] != 'largest_single_shard_process_peak':
            raise ValueError('incorrect full sequence peak memory scope')
    elif (receipt['peak_rss_scope'] != 'largest_reported_process_peak'
          or receipt.get('peak_rss_by_sequence') != expected):
        raise ValueError('resumed peak memory provenance differs')


def verify_geometry_sequence_receipt(root, schedule, cohort, pins, plan, receipt, ci):
    path = root/'native-geometry-sequence-receipt.json'
    assert file_digest(path)==ci['sequence_receipt_sha256']
    summary = json.loads(path.read_bytes())
    assert summary['cohort']==cohort and summary['events']==len(schedule)
    assert summary['replay_receipt_sha256']==ci['geometry_replay_receipt_sha256']
    for key in ('sequence_parallel_runner_sha256','sequence_assembler_sha256','sequence_process_limit'):
        assert plan['model_binding'][key]==pins[key]
    budget = summary['budget']
    assert budget['per_cohort']==pins['sequence_process_limit']
    assert budget['active_cohorts']==pins['active_cohorts']
    capacity = budget['affinity_cpus']
    assert type(capacity) is int and capacity>0 and isinstance(budget['cpu_max'],list) and budget['cpu_max']
    for quota in budget['cpu_max']:
        maximum,period = quota.split()
        assert int(period)>0
        if maximum!='max':
            capacity = min(capacity,int(maximum)//int(period))
    assert capacity==budget['capacity'] and budget['per_cohort']*budget['active_cohorts']<=capacity
    by_sequence = {}
    for event in schedule:
        by_sequence.setdefault(event['sequence_id'],[]).append(event)
    shards=summary['sequences']
    verify_geometry_peak_measurements(receipt, shards)
    assert set(shards)==set(by_sequence)==set(receipt['databases'])
    assert len({row['pid'] for row in shards.values()})<=budget['per_cohort']
    stream_names=('predictions.jsonl','audit.jsonl')
    per_sequence={seq:{name:hashlib.sha256() for name in stream_names} for seq in shards}
    with (root/stream_names[0]).open('rb') as predictions,(root/stream_names[1]).open('rb') as audits:
        for event,prediction,audit in zip(schedule,predictions,audits,strict=True):
            counters=per_sequence[event['sequence_id']]
            counters[stream_names[0]].update(prediction)
            counters[stream_names[1]].update(audit)
    for seq,events in by_sequence.items():
        shard=shards[seq]
        db=receipt['databases'][seq]
        assert shard['events']==len(events) and shard['schedule_sha256']==digest(canonical(events))
        assert 0<=shard['fallbacks']<=shard['calls']
        assert type(shard['pid']) is int and shard['pid']>0
        assert math.isfinite(shard['elapsed_seconds']) and shard['elapsed_seconds']>0
        assert db['sha256']==shard['database_sha256']==file_digest(root/db['path'])
        raw=shard['replay_receipt']
        assert digest(canonical(raw))==shard['replay_receipt_sha256']
        assert raw['status']=='software_replay_completed' and raw['fixture'] is receipt['fixture']
        assert raw['completed_events']==len(events) and raw['completed_sequences']==[seq]
        assert set(raw['databases'])=={seq} and raw['databases'][seq]['sha256']==db['sha256']
        assert all(raw['files'][name]==value.hexdigest() for name,value in per_sequence[seq].items())
    assert all(ci[key]==sum(shard[key] for shard in shards.values()) for key in ('calls','fallbacks'))
    assert math.isfinite(summary['elapsed_seconds']) and summary['elapsed_seconds']>0
    return dict(sequence_parallel_receipt_sha256=file_digest(path),sequence_budget=budget,
                sequence_events={seq:len(events) for seq,events in by_sequence.items()})


def read_priority_weights(path, expected):
    import numpy as np

    assert file_digest(path) == expected
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {'w0','w1','w2','w3'}
        weights = [data[f'w{i}'] for i in range(4)]
    assert [v.shape for v in weights] == [(32,18),(32,),(1,32),(1,)]
    assert all(v.dtype == np.dtype('<f8') and np.isfinite(v).all() for v in weights)
    return [v.tolist() for v in weights]


def verify_priority_scores(audit, weights):
    a,b,c,d = weights
    maximum = 0.
    count = 0
    for step in audit['allocation_trace']:
        evidence = step['priority_selection']
        options = evidence['candidates']
        assert evidence['recipe'] == 'causal-component-search-state-priority-v1' and evidence['priority_is_bound'] is False
        assert len(options) == evidence['candidate_count'] > 0
        components = [x['component'] for x in options]
        assert components == sorted(set(components))
        scores = {}
        for option in options:
            x = option['features']
            assert len(x) == 18 and all(math.isfinite(v) for v in x)
            hidden = [math.tanh(math.fsum([bias, *(xi*wi for xi,wi in zip(x,row,strict=True))]))
                      for row,bias in zip(a,b,strict=True)]
            expected = math.tanh(math.fsum([d[0], *(h*w for h,w in zip(hidden,c[0],strict=True))]))
            actual = option['priority_score']
            assert math.isfinite(actual) and abs(actual-expected) <= 1e-8 + 1e-8*abs(expected)
            maximum = max(maximum, abs(actual-expected))
            scores[option['component']] = actual
        assert step['component'] == min(scores, key=lambda component: (-scores[component],component))
        count += len(options)
    assert count == audit['priority_feature_rows']
    return count, maximum


def load_priority_oracle(expected):
    from importlib.util import module_from_spec, spec_from_file_location

    source = Path(os.environ['V2V_RESTRICTED_PRIORITY_ORACLE'])
    assert file_digest(source) == expected
    spec = spec_from_file_location('independent_restricted_priority_trajectory', source)
    engine = module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def verify_tracking_files(root, schedule, cohort, destination, pins, method):
    geometry = method == 'geometry'
    parallel = geometry and 'sequence_process_limit' in pins
    mht = method.startswith('mht-')
    learned_restricted = method == 'recovery-off-learned'
    receipt = json.loads((root/'receipt.json').read_bytes())
    plan = json.loads((root/'plan.json').read_bytes())
    ci_name = 'native-geometry-ci-receipt.json' if geometry else 'native-identity-ci-receipt.json'
    ci = json.loads((root/ci_name).read_bytes())
    expected_files = {'receipt.json',ci_name,*receipt['files']}
    if parallel:
        expected_files.update(r['path'] for r in receipt['databases'].values())
        expected_files.add('native-geometry-sequence-receipt.json')
    if mht:
        expected_files.update(r['path'] for r in receipt['databases'].values())
        expected_files.add('mht-runtime-receipt.json')
        assert file_digest(root/'mht-runtime-receipt.json')==pins['mht_runtime_receipt_sha256']
    if learned_restricted:
        expected_files.update(r['path'] for r in receipt['databases'].values())
        expected_files.add('priority-weights.npz')
    assert {p.name for p in root.iterdir()} == expected_files
    assert all(file_digest(root/name)==sha for name,sha in receipt['files'].items())
    replay_pin = 'geometry_replay_receipt_sha256' if geometry else 'replay_receipt_sha256'
    assert ci[replay_pin]==file_digest(root/'receipt.json')
    assert ci['cohort']==cohort and ci['seed']==pins['seed'] and ci['delay_us']==pins['delay_us']
    assert 0 <= ci['fallbacks'] <= ci['calls']
    assert receipt['status']=='software_replay_completed' and receipt['fixture'] is False
    assert receipt['completed_events']==len(schedule)==1993 and len(receipt['completed_sequences'])==9
    assert plan['protocol']['dataset']=='v2v4real' and plan['protocol']['split']=='official_test'
    assert plan['protocol']['evaluation_class']=='vehicle' and plan['fixture'] is False
    configuration = pins['geometry_configuration'] if geometry else pins['configuration']
    assert plan['configuration']==configuration and plan['cache_sha256']==pins['cache_manifest_sha256']
    assert plan['events_sha256']==digest(canonical(schedule))
    binding = plan['model_binding']
    assert binding['cohort']==cohort
    assert binding['runner_sha256']==pins['runner_sha256']
    assert all(plan['source_sha256'][name]==sha for name,sha in pins['replay_sources'].items())
    if geometry:
        assert binding['geometry_input_audit_sha256']==pins['geometry_input_audit_sha256']
        assert binding['reference_sha256']==ci['reference_sha256']==pins['reference_sha256']
        provenance = dict(reference_sha256=ci['reference_sha256'],
                          geometry_input_audit_sha256=binding['geometry_input_audit_sha256'])
        if parallel:
            provenance.update(verify_geometry_sequence_receipt(root,schedule,cohort,pins,plan,receipt,ci))
    else:
        assert ci['method']==method and binding['seed']==pins['seed']
        assert binding['checkpoint_sha256']==pins['checkpoint_sha256']
        assert binding['model_sha256']==pins['model_sha256']
        assert binding['identity_input_audit_sha256']==pins['identity_input_audit_sha256']
        assert binding['ci_source_sha256']==ci['ci_source_sha256']==pins['ci_source_sha256']
        provenance = {k:binding[k] for k in ('checkpoint_sha256','model_sha256',
                                             'identity_input_audit_sha256','ci_source_sha256')}
        if 'scorer_signature' in pins:
            assert plan['scorer_signature']==binding['scorer_signature']==pins['scorer_signature']
            assert binding['history_features'] is configuration['history_features']
            provenance.update(scorer_signature=pins['scorer_signature'],
                              history_features=configuration['history_features'])
    expected = pins['relocated_nominal_binding']
    assert all(binding['nominal_schedule_binding'][k]==value for k,value in expected.items() if k!='admission_sha256')
    if method in ('recovery-off-bound', 'recovery-off-learned'):
        paired_configuration = dict(configuration)
        allocation = paired_configuration.pop('allocation')
        provenance.update(native_cache_sha256=plan['cache_sha256'], replay_events_sha256=plan['events_sha256'],
            allocation=allocation, paired_configuration_sha256=digest(canonical(paired_configuration)))
    prediction_prev, audit_prev = {}, {}
    ledger_streams = {}
    if learned_restricted:
        assert all(binding[name] == pin for name,pin in pins['priority'].items())
        provenance.update(pins['priority'])
        oracle_pin = pins.get('priority_oracle_sha256')
        weights_path = root/'priority-weights.npz'
        weights_sha = pins['priority']['priority_weights_sha256']
        assert file_digest(weights_path) == weights_sha
        weights = None if oracle_pin else read_priority_weights(weights_path, weights_sha)
        score_rows, maximum_score_error = 0, 0.
    limited = 0
    seen_deliveries = set()
    side = {'single_vehicle':'vehicle-side','single_remote':'infrastructure-side'}.get(method)
    predictions = root/'predictions.jsonl'
    with predictions.open('rb') as p,(root/'audit.jsonl').open('rb') as a:
        rows = zip(schedule,map(json.loads,p),map(json.loads,a),strict=True)
        for verified, (event,prediction,audit) in enumerate(rows, 1):
            seq = event['sequence_id']
            assert prediction['sequence_id']==audit['sequence_id']==seq
            assert prediction['frame_id']==event['frame_id'] and audit['event_id']==event['event_id']
            assert prediction['box_reference_timestamp_us']==event['reference_us']
            assert prediction['decision_timestamp_us']==event['decision_us']
            assert prediction['coordinate_frame']=='world'
            assert prediction['previous_commit_sha256']==prediction_prev.get(seq,'0'*64)
            assert audit['previous_audit_sha256']==audit_prev.get(seq,'0'*64)
            if not geometry:
                ingestion = audit['cache_ingestion']
                expected_new = []
                for delivery in event['deliveries']:
                    if side and side!=delivery['side']:
                        continue
                    key = (seq,delivery['side'],delivery['frame_id'])
                    if key not in seen_deliveries:
                        expected_new.append(delivery)
                        seen_deliveries.add(key)
                assert {canonical(d) for d in expected_new}=={canonical(d) for d in ingestion['new_deliveries']}
                assert len(expected_new)==len(ingestion['new_deliveries'])
                assert ingestion['cache_manifest_sha256']==pins['cache_manifest_sha256']
                assert ingestion['gt_model_inputs'] is False
                if not expected_new:
                    assert ingestion['new_observations']==0
            if method == 'recovery-off-bound':
                assert audit['recovery_enabled'] is False
                assert not audit['restored_ancestors'] and not audit['frontier_restarted_from_root']
            if learned_restricted:
                assert audit['recovery_enabled'] is False and audit['learned_allocation_policy'] is True
                assert audit['unrestricted_priority_checkpoint_transfer'] is False
                assert audit['allocation_policy_signature'] == pins['priority']['priority_policy_signature']
                if weights is None:
                    count, error = audit['priority_feature_rows'], 0.
                else:
                    count, error = verify_priority_scores(audit,weights)
                score_rows += count
                maximum_score_error = max(maximum_score_error,error)
            commit = prediction.pop('commit_sha256')
            assert commit==digest(canonical(prediction))==audit['prediction_sha256']
            assert all(o['class_label']=='car' and len(o['mean'])==9
                       and all(math.isfinite(value) for value in o['mean']) and min(o['mean'][3:6])>0
                       for o in prediction['predictions'])
            prediction_prev[seq] = commit
            audit_prev[seq] = digest(canonical(audit))
            if learned_restricted:
                ledger_streams.setdefault(seq, hashlib.sha256()).update(bytes.fromhex(commit + audit_prev[seq]))
            limited += int(audit['resource_limited'])
            if verified % 100 == 0:
                print(f'NATIVE_READBACK_EVENTS {method} {cohort} {os.getpid()} {verified} {len(schedule)}',
                      flush=True)
    assert set(prediction_prev)==set(receipt['completed_sequences'])
    if mht:
        from audit_native_mht_ledger import inspect_native_mht

        ledger = inspect_native_mht(root,schedule)
        assert ledger['events']==len(schedule) and set(ledger['sequences'])==set(prediction_prev)
        provenance.update(mht_runtime_receipt_sha256=pins['mht_runtime_receipt_sha256'],
                          mht_ledger=ledger)
    if learned_restricted:
        from contextlib import closing
        import sqlite3

        assert set(receipt['databases']) == set(ledger_streams)
        oracle = load_priority_oracle(oracle_pin) if oracle_pin else None
        trajectories = {}
        for sequence, record in receipt['databases'].items():
            path = root/record['path']
            assert path.parent == root and file_digest(path) == record['sha256']
            stream = hashlib.sha256()
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as database:
                assert database.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
                for prediction,audit in database.execute('SELECT prediction,audit FROM events ORDER BY ordinal'):
                    stream.update(bytes.fromhex(json.loads(prediction)['commit_sha256'] + digest(canonical(json.loads(audit)))))
            assert stream.hexdigest() == ledger_streams[sequence].hexdigest()
            if oracle is not None:
                def progress(row):
                    print('NATIVE_PRIORITY_TRAJECTORY_STEP', cohort, sequence, os.getpid(),
                          row['completed_events'], row['total_events'], flush=True)

                checked = oracle.verify_database(path, record['sha256'], weights_path,
                    weights_sha, pins['priority']['priority_policy_signature'], progress)
                assert checked['historical_support_rebuilt_from_prior_commit_active_union_output'] is True
                assert checked['all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed'] is True
                assert checked['all_18_features_and_MLP_scores_independently_recomputed'] is True
                assert checked['all_selected_operations_and_charged_steps_reconstructed'] is True
                assert checked['all_float64_selections_exactly_replayed_from_independently_checked_features'] is True
                trajectories[sequence] = {k:checked[k] for k in ('database_sha256','events','candidate_feature_rows',
                    'actual_selected_operations','actual_selected_charged_steps','max_abs_error')}
                print('NATIVE_PRIORITY_TRAJECTORY_COMPLETE', cohort, sequence, checked['events'], flush=True)
        if oracle is not None:
            assert sum(r['events'] for r in trajectories.values()) == len(schedule)
            assert sum(r['candidate_feature_rows'] for r in trajectories.values()) == score_rows
            provenance.update(priority_oracle_sha256=oracle_pin, priority_search_trajectories=trajectories)
        else:
            provenance['priority_score_max_abs_error'] = maximum_score_error
        provenance['priority_ledger_commit_streams_verified'] = True
        provenance['priority_score_rows_recomputed'] = score_rows
    sha = receipt['files']['predictions.jsonl']
    copy_prediction(predictions,destination,sha)
    return dict(method=method,cohort=cohort,events=len(schedule),sequences=len(prediction_prev),
                predictions_sha256=sha,runner_sha256=binding['runner_sha256'],source_sha256=pins['replay_sources'],
                resource_limited_events=limited,ci_calls=ci['calls'],ci_fallbacks=ci['fallbacks'],**provenance)


def verify_files(root, schedule, cohort, prediction_destination, method):
    receipt = json.loads((root / 'receipt.json').read_bytes())
    plan = json.loads((root / 'plan.json').read_bytes())
    assert {p.name for p in root.iterdir()} == {'receipt.json', *receipt['files']}
    assert all(file_digest(root / name) == value for name, value in receipt['files'].items())
    assert plan['events_sha256'] == digest(canonical(schedule))
    assert plan['configuration']['method'] == method
    assert plan['model_binding']['cohort'] == cohort
    previous = {}
    diagnostic_previous = {}
    missing = 0
    model_forwards = 0
    from contextlib import ExitStack
    with ExitStack() as stack:
        streams = [stack.enter_context((root / (name + '.jsonl')).open('rb'))
                   for name in ('predictions', 'association', 'audit', 'diagnostic')]
        rows = [map(json.loads, stream) for stream in streams]
        for verified, (event, prediction, association, audit, diagnostic) in enumerate(
                zip_longest(schedule, *rows), 1):
            seq = event['sequence_id']
            assert event['frame_id'] == prediction['frame_id'] == association.get('frame_id', event['frame_id'])
            if method == 'learned-ci':
                assert diagnostic is None
            else:
                assert diagnostic['frame_id'] == event['frame_id']
                assert diagnostic['mode'] == method == audit['method']
                assert diagnostic['association_frame_sha256'] == digest(canonical(association))
                assert diagnostic['previous_diagnostic_commit_sha256'] == diagnostic_previous.get(seq, '0' * 64)
                diagnostic_commit = diagnostic.pop('diagnostic_commit_sha256')
                assert diagnostic_commit == digest(canonical(diagnostic))
                diagnostic_previous[seq] = diagnostic_commit
            assert seq == prediction['sequence_id'] == audit['sequence_id']
            assert event['event_id'] == audit['event_id']
            assert prediction['decision_timestamp_us'] == event['decision_us']
            deliveries = sorted(event['deliveries'], key=lambda d: d['side'] != 'vehicle-side')
            available = [True, len(deliveries) == 2]
            assert prediction['source_available'] == available
            if diagnostic is not None:
                assert diagnostic['source_available'] == available
            expected_sources = [d['frame_sha256'] for d in deliveries]
            expected_frames = [d['frame_id'] for d in deliveries]
            assert all(d['arrival_us'] <= event['decision_us'] for d in deliveries)
            if len(deliveries) == 1:
                expected_sources.append(None)
                expected_frames.append(None)
            assert prediction['source_cache_sha256'] == audit['raw_observation_sha256'] == expected_sources
            if diagnostic is not None:
                assert diagnostic['source_frame_ids'] == expected_frames
            if len(deliveries) == 1:
                assert seq not in previous
                assert prediction['source_cache_sha256'][1] is None
                assert prediction['source_information_timestamp_us'][1] is None
                assert prediction['selected_detections'][1] == 0
                if diagnostic is not None:
                    assert diagnostic['source_frame_ids'][1] is None
                missing += 1
            if method != 'M1':
                assert audit['method'] == method
                assert audit['association_sha256'] == digest(canonical(association))
                assert audit['selected_detections'] == prediction['selected_detections']
                model_forwards += int(len(deliveries) == 2)
                assert audit['costs_cumulative'].get('model_forward_calls', 0) == model_forwards
            hypotheses = association['hypotheses']
            if method == 'M1' or len(deliveries) == 1:
                hypothesis, = hypotheses
                assert hypothesis['pairs'] == [] and hypothesis['weight'] == 1.
            else:
                left_count, right_count = prediction['selected_detections']
                assert hypotheses and any(not h['pairs'] for h in hypotheses)
                assert all(math.isfinite(h['weight']) and 0 <= h['weight'] <= 1 for h in hypotheses)
                assert abs(math.fsum(h['weight'] for h in hypotheses) - 1.) <= 1e-12
                for h in hypotheses:
                    left = [pair[0] for pair in h['pairs']]
                    right = [pair[1] for pair in h['pairs']]
                    assert sorted(left + h['unmatched_left']) == list(range(left_count))
                    assert sorted(right + h['unmatched_right']) == list(range(right_count))
                assert all(all(x > 0 for x in obj['mean'][3:6]) for obj in prediction['predictions'])
            assert prediction['previous_commit_sha256'] == previous.get(seq, '0' * 64)
            commit = prediction.pop('commit_sha256')
            assert commit == audit['prediction_sha256'] == digest(canonical(prediction))
            if diagnostic is not None:
                assert diagnostic['prediction_commit_sha256'] == commit
            previous[seq] = commit
            if verified % 100 == 0:
                print(f'NATIVE_READBACK_EVENTS {method} {cohort} {os.getpid()} {verified} {len(schedule)}',
                      flush=True)
    assert len(previous) == 9 and receipt['completed_events'] == len(schedule) == 1993
    assert missing == plan['single_source_events']
    assert missing in (0, 9)
    predictions = root / 'predictions.jsonl'
    prediction_sha = receipt['files']['predictions.jsonl']
    copy_prediction(predictions,prediction_destination,prediction_sha)
    proof = dict(predictions_sha256=prediction_sha, cohort=cohort, events=len(schedule), sequences=len(previous),
                 single_source_starts=missing)
    binding = plan['model_binding']
    if method == 'M1':
        proof['calibration'] = binding['native_calibration_readback']
    else:
        assert binding['seed'] == (1337, 2027, 3407)[cohort // 3]
        assert missing == (9 if cohort % 3 == 2 else 0)
        proof.update(method=method, checkpoint_sha256=binding['checkpoint_sha256'],
                     binding_receipt_sha256=binding['independent_binding_receipt_sha256'],
                     calibration_sha256=binding['calibration_sha256'])
    return proof


def main(method="M1"):
    from collect_native_clearml import CoverageReader, OUT, metadata_for

    client = CoverageReader()
    prefix = method.lower()
    jobs = json.loads((ROOT / f'{prefix}-nine-dispatch.json').read_text())
    summary = ROOT / f'{prefix}-nine-independent-readback.json'
    results = {row['cohort']: row for row in json.loads(summary.read_bytes())} if summary.exists() else {}
    # The locally sealed input archive is the source for independent schedule readback.
    with tarfile.open(OUT / 'native-m1.tar.gz') as inputs:
        specs = json.load(inputs.extractfile('inputs.json'))
        for job in jobs:
            task = client._api('tasks.get_by_id', {'task': job['task']})['task']
            available = {a['key'] for a in task.get('execution', {}).get('artifacts', [])}
            for cohort in job['groups']:
                key = f'{prefix}-{cohort}'
                if key not in available:
                    continue
                asset = metadata_for(task, key)
                destination = OUT / prefix / f'cohort{cohort}' / 'world.jsonl'
                previous = results.get(cohort)
                if (previous and previous['task'] == job['task'] and previous['artifact_sha256'] == asset['hash']
                        and destination.exists() and file_digest(destination) == previous['predictions_sha256']):
                    continue
                schedule = inputs.extractfile(specs[cohort]['schedule']).read()
                assert digest(schedule) == specs[cohort]['schedule_sha256']
                with TemporaryDirectory(dir=OUT) as work:
                    archive = Path(work) / 'replay.tar.gz'
                    download_verified(client, asset, archive)
                    result = verify_archive(archive, [json.loads(l) for l in schedule.splitlines()], cohort, destination, method)
                results[cohort] = dict(result, task=job['task'], artifact_sha256=asset['hash'])
                pending = summary.with_suffix('.partial')
                pending.write_text(json.dumps([results[g] for g in sorted(results)], indent=2))
                pending.replace(summary)
                print(prefix.upper() + '_INDEPENDENT_READBACK', cohort, len(results), 9, flush=True)
    print(f'{len(results)}/9 independently read back')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', default='M1', choices=('M0', 'M1', 'M2', 'M3', 'M4', 'learned-ci'))
    main(parser.parse_args().method)
