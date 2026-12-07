"""Candidate original event/factor checks for one complete rank, not forest semantics.
Generated from the SHA-bound streamed-event candidate; no network or cleanup.
Caller must first independently bind full archive, input, model and runtime identities.
"""
import hashlib
import json
import math
from pathlib import Path
import sqlite3

# Caller may bind an observer; it cannot change acceptance values or tolerances.
PROGRESS = None

def observe(phase, completed, unit, outcome=None):
    if PROGRESS is not None:
        PROGRESS({'stage':phase,'completed':completed,'unit':unit,'outcome':outcome})

def sha(path):
    digest = hashlib.sha256()
    count = 0
    phase = 'sha:' + str(path)
    observe(phase, 0, 'bytes')
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
            count += len(block)
            observe(phase, count, 'bytes')
    observe(phase, count, 'bytes', 'completed')
    return digest.hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()

def normalized_factors(values):
    assert values and all((math.isfinite(v) for v in values))
    maximum = max(values)
    total = maximum + math.log(sum((math.exp(v - maximum) for v in values)))
    return tuple((v - total for v in values))

def verify_rank(rank_directory, rank, world, plan, checkpoint, expected, events, groups, method):
    rank_directory = Path(rank_directory)
    checked = []
    for sequence in sorted(groups)[rank::world]:
        directory = rank_directory / f'rank-{rank}' / sequence
        receipt = json.loads((directory / 'receipt.json').read_bytes())
        per_plan = json.loads((directory / 'plan.json').read_bytes())
        assert per_plan['configuration'] == plan['configuration'] and per_plan['fixture'] is False
        assert per_plan['model_binding']['checkpoint_sha256'] == plan['checkpoint']['sha256']
        assert per_plan['model_binding']['model_sha256'] == checkpoint['model_sha256']
        assert per_plan['events_sha256'] == hashlib.sha256(canonical(groups[sequence])).hexdigest()
        if method == 'rbf':
            for name, digest in plan['exclusive_patches'].items():
                assert per_plan['source_sha256'][name] == digest
            for name, spec in plan['source_replacements'].items():
                assert per_plan['source_sha256'][name] == spec['sha256']
        assert receipt['status'] == 'software_replay_completed' and receipt['completed_events'] == len(groups[sequence])
        for name, digest in receipt['files'].items():
            assert sha(directory / name) == digest
        database = receipt['databases'][sequence]
        assert sha(directory / database['path']) == database['sha256']
        db = sqlite3.connect((directory / database['path']).resolve().as_uri() + '?mode=ro', uri=True)
        try:
            integrity_phase = 'sqlite_integrity:' + sequence
            vm_steps = 0
            observe(integrity_phase, 0, 'sqlite_vm_instructions_lower_bound')
            def sqlite_progress():
                nonlocal vm_steps
                vm_steps += 100000
                observe(integrity_phase, vm_steps, 'sqlite_vm_instructions_lower_bound')
                return 0
            db.set_progress_handler(sqlite_progress, 100000)
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            db.set_progress_handler(None, 0)
            observe(integrity_phase, vm_steps, 'sqlite_vm_instructions_lower_bound', 'completed')
            commit_count = db.execute('SELECT COUNT(*) FROM events').fetchone()[0]
            assert commit_count == len(groups[sequence])
            observe('events:' + sequence, 0, 'verified_events')
            commits = db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal')
            with (directory / 'predictions.jsonl').open('rb') as preds, (directory / 'audit.jsonl').open('rb') as audits:
                count = 0
                for event, (ordinal, event_id, prediction, audit), p, a in zip(groups[sequence], commits, preds, audits):
                    assert ordinal == count
                    assert event_id == event['event_id'] and p.rstrip(b'\n') == prediction and (a.rstrip(b'\n') == audit)
                    value = json.loads(audit)
                    assert value['cache_ingestion']['new_deliveries'] == event['deliveries']
                    assert value['cache_ingestion'].get('old_rows_rescored', False) is False
                    if method == 'rbf':
                        assert value['explicit_residual_partition'] is True and value['residual_partition_version'] == 1
                        assert all((c['representation'] == 'exclusive_root_partition_regions_v1' for c in value['components']))
                    count += 1
                    observe('events:' + sequence, count, 'verified_events')
                assert count == commit_count and (not preds.read(1)) and (not audits.read(1))
            observe('events:' + sequence, count, 'verified_events', 'completed')
            observe('factors:' + sequence, 0, 'verified_observation_rows')
            count = 0
            verified_potentials = 0
            maximum = 0.0
            for i, node, raw, digest in db.execute('SELECT i,node_id,raw,sha FROM observations ORDER BY i'):
                assert i == count and hashlib.sha256(raw).hexdigest() == digest
                reference = expected[sequence][i]
                observation = json.loads(raw)
                assert reference['row'] == i and reference['node_id'] == node
                assert observation['features'][141] == (observation['state_us'] - events['origin_us_by_sequence'][sequence]) / 100000000.0
                assert observation['node']['information_us'] <= observation['node']['arrival_us']
                potentials = db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (i,)).fetchall()
                assert [p for p, w in potentials] == [-1] + reference['context_indices'][:-1]
                values = normalized_factors(tuple((float(v) for v in reference['logits'])))
                assert len(potentials) == len(values)
                verified_potentials += len(potentials)
                for (_, actual), value in zip(potentials, values):
                    assert math.isfinite(actual) and abs(actual - value) <= 0.0001 + 0.0001 * abs(value)
                    maximum = max(maximum, abs(actual - value))
                count += 1
                observe('factors:' + sequence, count, 'verified_observation_rows')
            assert count == len(expected[sequence])
            assert db.execute('SELECT COUNT(*) FROM potentials').fetchone()[0] == verified_potentials
            observe('factors:' + sequence, count, 'verified_observation_rows', 'completed')
            checked.append(dict(sequence_id=sequence, events=commit_count, nodes=count, max_factor_difference_to_admitted_final_refit_forward=maximum, database_sha256=database['sha256']))
        finally:
            db.close()
        print(json.dumps(dict(stage='independent_rank_bytes_events_factors', rank=rank, completed_sequences=len(checked), total_sequences=len(sorted(groups)[rank::world]), whole_forest_accepted=False, ETA_seconds=None, ETA_reason='heterogeneous SQLite and archive costs')), flush=True)
    return checked
