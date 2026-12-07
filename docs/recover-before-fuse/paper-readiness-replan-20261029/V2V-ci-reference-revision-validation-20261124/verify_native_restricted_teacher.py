"""Check a native teacher's event/commit lineage and counterfactual label arithmetic."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
import hashlib
import json
import math
from multiprocessing import get_context
import os
import sqlite3
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from dispatch_native_restricted_teacher import PLAN, REGISTRY, ROOT, canonical, witness_configuration
from read_native_metric_receipt import digest

SCOPE = 'conditional_on_irreversibly_pruned_support'
KIND = 'persistent_exclusive_recovery_off_allocation_teacher_v1'
WITNESSED_KIND = 'persistent_exclusive_recovery_off_teacher_raw_probe_witness_v1'
FEATURE_COUNT = 18
FEATURE_RECIPE = 'causal-component-search-state-priority-v1'
TARGET_RECIPE = 'signed_weighted_model_decision_bound_reduction_per_charged_step_v1'


def commitment(row):
    return hashlib.sha256(canonical(row)).hexdigest()


def check_options(record):
    if (record['feature_recipe'], record['target_recipe']) != (FEATURE_RECIPE, TARGET_RECIPE):
        raise ValueError('unexpected native teacher recipe')
    if record['future_or_gt_inputs'] is not False or record['labels_are_model_not_true_risk'] is not True:
        raise ValueError('unexpected native teacher label provenance')
    options = record['candidates']
    if not 1 <= len(options) <= 4096:
        raise ValueError('invalid native teacher candidate count')
    for row in options:
        x = row['features']
        target = row['target']
        before, after = row['model_bound_before'], row['model_bound_after']
        steps = row['charged_steps']
        if (row['model_bound_scope'] != SCOPE or len(bytes.fromhex(row['historical_support_sha256'])) != 32
                or len(x) != FEATURE_COUNT or not all(math.isfinite(v) for v in (*x, target, before, after))
                or abs(target) > 1 + 1e-12 or type(steps) is not int or steps < 0):
            raise ValueError('invalid restricted teacher candidate')
        if abs(target - x[0] * (before - after) / max(1, steps)) > 1e-12:
            raise ValueError('restricted teacher target arithmetic differs')
    return len(options)


def verify_trace(replay, schedule, *, schema=KIND):
    counts = defaultdict(lambda: dict(events=0, groups=0, rows=0))
    roots = defaultdict(lambda: ('0' * 64, '0' * 64))
    streams = defaultdict(hashlib.sha256)
    with (replay/'predictions.jsonl').open('rb') as predictions, (replay/'audit.jsonl').open('rb') as audits:
        for event, raw_prediction, raw_audit in zip(schedule, predictions, audits, strict=True):
            p, a = json.loads(raw_prediction), json.loads(raw_audit)
            sequence = event['sequence_id']
            if ((p['sequence_id'], p['frame_id'], p['box_reference_timestamp_us'], p['decision_timestamp_us'])
                    != (sequence, event['frame_id'], event['reference_us'], event['decision_us'])
                    or (a['sequence_id'], a['event_id']) != (sequence, event['event_id'])):
                raise ValueError('restricted teacher event and schedule differ')
            if (a['kind'] != schema or a['priority_decision_support_scope'] != SCOPE
                    or a['training_trace_only'] is not True or a['offline_counterfactual_probes'] is not True
                    or a['recovery_enabled'] is not False or a['unrestricted_priority_checkpoint_transfer'] is not False):
                raise ValueError('restricted teacher execution flags differ')
            parent, audit_parent = roots[sequence]
            saved = p.pop('commit_sha256')
            if (p['previous_commit_sha256'] != parent or a['previous_audit_sha256'] != audit_parent
                    or saved != commitment(p) or saved != a['prediction_sha256']):
                raise ValueError('restricted teacher commit chain differs')
            roots[sequence] = saved, commitment(a)
            streams[sequence].update(bytes.fromhex(saved + roots[sequence][1]))
            trace = a['allocation_trace']
            count = counts[sequence]
            count['events'] += 1
            count['groups'] += len(trace)
            count['rows'] += sum(check_options(event['allocation_training']) for event in trace)
    return {s: dict(count, stream_sha256=streams[s].hexdigest()) for s, count in counts.items()}


def verify_database_support(path, expected_sha, sequence, expected, *, schema=KIND):
    from tools.event_track_v2x import recovery_off_structure_oracle as structure

    stream = hashlib.sha256()
    examined = 0
    maximum_probe_error = 0.
    witnessed = schema == WITNESSED_KIND
    opened = closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) if witnessed else nullcontext()

    def event_witness(ordinal, prediction, audit, contexts):
        nonlocal examined, maximum_probe_error
        stream.update(bytes.fromhex(prediction['commit_sha256'] + commitment(audit)))
        bound = {c.summary['component']: (structure.digest(c.payload()), c.summary['weight']) for c in contexts}
        candidate_rows = 0
        charged = 0
        for selection in audit['allocation_trace']:
            record = selection['allocation_training']
            if record['behavior'] != 'weighted_eta_deterministic':
                raise ValueError('unexpected teacher behavior policy')
            candidates = record['candidates']
            ids = [r['component'] for r in candidates]
            if ids != sorted(set(ids)):
                raise ValueError('restricted teacher candidate order or uniqueness differs')
            candidate_rows += len(candidates)
            for row in candidates:
                pin, weight = bound[row['component']]
                x = row['features']
                if row['historical_support_sha256'] != pin or abs(x[0] - weight) > 1e-12:
                    raise ValueError('teacher candidate disagrees with independently derived historical support')
                if abs(x[17] - x[0] * x[1]) > 1e-12 or abs(row['model_bound_before'] - x[4]) > 1e-12:
                    raise ValueError('teacher candidate bound features disagree')
            chosen = min(candidates, key=lambda row: (-row['features'][17], row['component']))
            if (selection['component'] != chosen['component']
                    or selection['charged_search_steps'] != chosen['charged_steps']
                    or selection['work_kind'] != chosen['operation']['kind']):
                raise ValueError('committed teacher selection differs from its probe')
            charged += selection['charged_search_steps']
        if candidate_rows != audit['priority_feature_rows'] or charged != audit['search_steps']:
            raise ValueError('restricted teacher probe ledger disagrees with the event totals')
        if witnessed:
            maximum_probe_error = max(maximum_probe_error, trajectory.verify_event(prediction, audit, contexts))
        examined += candidate_rows

    def progress(report):
        print('RESTRICTED_TEACHER_INDEPENDENT_STEP', sequence, report['completed_events'],
              report['total_events'], 'pid', os.getpid(), flush=True)

    with opened as witness_db:
        if witnessed:
            from recompute_native_restricted_teacher_probe import SearchTrajectory

            config = json.loads(witness_db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
            trajectory = SearchTrajectory(witness_db, config)
        result = structure.verify_database(path, expected_sha, progress, expected_schema=schema, event_witness=event_witness)
        if witnessed:
            trajectory.finish()
            assert trajectory.events == result['events']
    if ((result['sequence_id'], result['events'], examined, stream.hexdigest())
            != (sequence, expected['events'], expected['rows'], expected['stream_sha256'])):
        raise ValueError('teacher SQL and archive streams differ')
    return dict(database_sha256=expected_sha, candidate_support_bindings=examined,
                counterfactual_candidates_recomputed=examined if witnessed else 0,
                causal_search_trajectory_reconstructed=witnessed,
                maximum_counterfactual_arithmetic_error=maximum_probe_error if witnessed else None,
                component_event_snapshots=result['component_event_snapshots'],
                predecessor_clauses=result['predecessor_clauses'],
                maximum_mass_error=result['max_abs_arithmetic_error'],
                oracle_sha256=digest(Path(structure.__file__)), tree_reference_sha256=structure.TREE_SHA)


def verify_databases(replay, inventory, counts, processes):
    if type(processes) is not int or not 1 <= processes <= len(inventory):
        raise ValueError('teacher readback process count must fit the independent sequences')
    if processes == 1:
        return {seq:verify_database_support(replay/db['path'],db['sha256'],seq,counts[seq],schema=WITNESSED_KIND)
                for seq,db in inventory.items()}
    with ProcessPoolExecutor(processes,mp_context=get_context('spawn')) as pool:
        jobs = {seq:pool.submit(verify_database_support,replay/db['path'],db['sha256'],seq,counts[seq],
                                schema=WITNESSED_KIND) for seq,db in inventory.items()}
        return {seq:job.result() for seq,job in jobs.items()}


def verify_production(replay, schedule_path, row, reference_pin, source_pins, *, processes=1):
    if digest(schedule_path) != row['schedule']['sha256']:
        raise ValueError('teacher schedule digest differs')
    schedule = [json.loads(line) for line in schedule_path.read_bytes().splitlines()]
    plan = json.loads((replay/'plan.json').read_bytes())
    receipt = json.loads((replay/'receipt.json').read_bytes())
    binding = plan['model_binding']
    protocol = plan['protocol']
    if (receipt['status'] != 'software_replay_completed' or receipt['fixture'] is not False or plan['fixture'] is not False
            or (protocol['dataset'], protocol['split'], protocol['evaluation_class']) != ('v2v4real', 'train', 'vehicle')
            or plan['configuration'] != witness_configuration(row) or plan['cache_sha256'] != row['cache_manifest_sha256']
            or binding['seed'] != row['seed'] or binding['checkpoint_sha256'] != row['checkpoint']['sha256']
            or binding['nominal_schedule_binding']['schedule']['remote_delay_us'] != row['delay_us']
            or binding['v2v_ci_reference_sha256'] != reference_pin or plan['events_sha256'] != commitment(schedule)
            or receipt['completed_sequences'] != row['sequences'] or receipt['completed_events'] != row['events']):
        raise ValueError('native teacher does not match the production plan')
    expected_sources = {p: source_pins[p] for p in plan['source_sha256']}
    required_sources = {p for p in source_pins if p.startswith('transvision/models/event_track_v2x/') and p.endswith('.py')}
    if expected_sources != plan['source_sha256'] or required_sources - expected_sources.keys():
        raise ValueError('native teacher source closure differs')
    pins = dict(receipt['files'])
    pins.update((db['path'], db['sha256']) for db in receipt['databases'].values())
    if set(pins) != {p.name for p in replay.iterdir()} - {'receipt.json'}:
        raise ValueError('native teacher evidence inventory differs')
    if any(digest(replay/name) != pin for name, pin in pins.items()):
        raise ValueError('native teacher evidence member changed')
    counts = verify_trace(replay, schedule, schema=WITNESSED_KIND)
    if sorted(counts) != row['sequences'] or sum(c['events'] for c in counts.values()) != row['events']:
        raise ValueError('native teacher trace coverage differs')
    if set(receipt['databases']) != counts.keys():
        raise ValueError('native teacher database coverage differs')
    databases = verify_databases(replay,receipt['databases'],counts,processes)
    return dict(sequences=counts, databases=databases, trace_and_target_arithmetic_verified=True,
                independent_historical_support_and_mass_verified=True,
                independent_observed_counterfactuals_recomputed=True,
                independent_causal_search_trajectory_reconstructed=True,
                priority_training_ready=False)

def collect(group, export_python=None, *, processes=1):
    row, = [r for r in json.loads(REGISTRY.read_bytes()) if group in r['groups']]
    client = CoverageReader()
    task = client.get_task(row['task'])
    assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == row['script_sha256']
    archive = metadata_for(task, f'restricted-teacher-{group}')
    receipt_asset = metadata_for(task, f'restricted-teacher-receipt-{group}')
    raw = client.read_artifact(receipt_asset)
    assert (len(raw), hashlib.sha256(raw).hexdigest()) == (receipt_asset['content_size'], receipt_asset['hash'])
    receipt = json.loads(raw)
    plan = json.loads(PLAN.read_bytes())
    group_plan = plan['groups'][group]
    assert (receipt['task'] == task['id'] and receipt['input_plan_sha256'] == digest(PLAN)
            and receipt['witness_mode'] == 'restricted_raw_v1')
    assert (receipt['group'], receipt['seed'], receipt['delay_us'], receipt['events']) == (
        group, group_plan['seed'], group_plan['delay_us'], group_plan['events'])
    assert (receipt['evidence_sha256'], receipt['evidence_bytes']) == (archive['hash'], archive['content_size'])
    local = json.loads((ROOT/'native-resource-train-input-readback.json').read_bytes())
    schedule = Path(local['groups_by_delay_us'][str(receipt['delay_us'])][str(receipt['seed'])]['schedule']['path'])
    code = json.loads((ROOT/'native-resource-measurement-code-package.json').read_bytes())
    assert plan['assets']['code']['sha256'] == code['archive_sha256']
    root = OUT / 'restricted-teacher'
    root.mkdir(exist_ok=True)
    path = root / f'cohort{group}-trace-readback.json'
    with TemporaryDirectory(dir=root) as temporary:
        temporary = Path(temporary)
        packed = temporary / 'evidence.tar.gz'
        download_verified(client, archive, packed)
        replay = temporary / 'replay'
        replay.mkdir()
        with tarfile.open(packed, 'r|gz') as source:
            seen = set()
            for member in source:
                if not member.isfile() or member.name != Path(member.name).name or member.name in seen:
                    raise ValueError('invalid or duplicated restricted teacher archive member')
                seen.add(member.name)
                source.extract(member, replay, filter='data')
        assert digest(replay/'receipt.json') == receipt['replay_receipt_sha256']
        source_pins = dict(code['members'], **row['witness_source_sha256'])
        proof = verify_production(replay,schedule,group_plan,plan['runtime_ci_source']['sha256'],
                                  source_pins,processes=processes)
        proof.update(task=task['id'], group=group, teacher_script_sha256=row['script_sha256'],
            replay_receipt_sha256=receipt['replay_receipt_sha256'], evidence_sha256=archive['hash'],
            remote_receipt_sha256=receipt_asset['hash'], input_plan_sha256=digest(PLAN),
            verifier_sha256=digest(Path(__file__)))
        pending = path.with_suffix('.partial')
        pending.write_bytes(canonical(proof))
        pending.replace(path)
        if export_python:
            from export_native_restricted_priority_training import export_verified

            training = root / f'cohort{group}-priority-training'
            export = export_verified(replay, training, proof, group_plan, package=code,
                worker_source=task['script']['diff'], source_pins=row['witness_source_sha256'], py=export_python)
            print('RESTRICTED_TEACHER_PRIORITY_INPUT_EXPORTED', group, str(training), export['training_manifest_sha256'], flush=True)
    print(path)


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('group', type=int, choices=range(9))
    args.add_argument('--export-python', type=lambda x: str(Path(x).absolute()),
                      help='Python runtime for the priority export after independent acceptance')
    args.add_argument('--processes',type=int,default=1,help='independent sequence verification processes')
    options = args.parse_args()
    collect(options.group,options.export_python,processes=options.processes)
