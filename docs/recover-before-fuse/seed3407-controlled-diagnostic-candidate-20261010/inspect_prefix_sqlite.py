"""Independent event/factor diagnostic. Never recovers original SQLite journals.

This is deliberately not forest/branch-state or scientific acceptance. A hot
journal snapshot remains diagnostic even if all visible rows pass these checks.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tarfile
import tempfile


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def inspect(archive, archive_sha, plan, events_path, forward_dir, rank, sequence):
    assert plan['seed'] == 3407 and plan['world_size'] == 4 and 0 <= rank < 4
    assert digest_file(archive) == archive_sha, 'archive registered SHA differs'
    assert digest_file(events_path) == plan['events']['sha256']
    assert Path(events_path).stat().st_size == plan['events']['bytes']
    event_asset = json.loads(Path(events_path).read_bytes())
    assert event_asset['cache_manifest_sha256'] == plan['cache_manifest']['sha256']
    assert sequence == sorted(event_asset['origin_us_by_sequence'])[rank]
    selected = [e for e in event_asset['events'] if e['sequence_id'] == sequence][:104]
    assert len(selected) == 104
    reference = []
    for index, spec in enumerate(plan['forward_outputs']):
        path = Path(forward_dir) / ('predictions-rank%d.jsonl' % index)
        assert path.stat().st_size == spec['bytes'] and digest_file(path) == spec['sha256']
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['sequence_id'] == sequence:
                    reference.append(row)
    assert reference
    assert [r['row'] for r in reference] == list(range(len(reference)))
    prefix = 'rank-%d/%s/' % (rank, sequence)
    with tempfile.TemporaryDirectory(prefix='rbf-prefix-diagnostic-') as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            assert len({m.name for m in members}) == len(members)
            for member in members:
                assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                assert member.isdir() or member.isfile(), 'nonordinary archive member'
            databases = [m for m in members if m.name.startswith(prefix) and m.name.endswith('.sqlite')]
            assert len(databases) == 1
            db_member = databases[0]
            for member in members:
                if member.isfile() and member.name.startswith(prefix):
                    dest = root / member.name[len(prefix):]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, dest.open('xb') as target:
                        for block in iter(lambda: source.read(1024**2), b''):
                            target.write(block)
        db_path = root / db_member.name[len(prefix):]
        recorded_plan = json.loads((root / 'plan.json').read_bytes())
        assert recorded_plan['configuration'] == plan['configuration']
        assert recorded_plan['fixture'] is False and recorded_plan['expected_sequences'] == [sequence]
        assert recorded_plan['cache_sha256'] == plan['cache_manifest']['sha256']
        full_schedule = [e for e in event_asset['events'] if e['sequence_id'] == sequence]
        schedule = selected if recorded_plan['expected_events'] == 104 else full_schedule
        assert recorded_plan['expected_events'] == len(schedule)
        assert recorded_plan['events_sha256'] == digest(schedule)
        binding = recorded_plan['model_binding']
        assert binding['seed'] == 3407 and binding['dataset'] == 'spd' and binding['fit_split'] == 'train'
        assert binding['checkpoint_sha256'] == plan['checkpoint']['sha256']
        assert binding['model_sha256'] == plan['final_refit_model_sha256']
        before = digest_file(db_path)
        sidecars = {suffix: db_path.with_name(db_path.name + suffix).stat().st_size
                    for suffix in ('-journal', '-wal', '-shm')
                    if db_path.with_name(db_path.name + suffix).exists()}
        # Immutable is intentional: no mutation/recovery of the preserved evidence.
        db = sqlite3.connect(db_path.as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            rows = db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal').fetchall()
            assert 0 < len(rows) <= 104
            previous_prediction = previous_audit = '0' * 64
            prediction_lines = (root / 'predictions.jsonl').read_bytes().splitlines()
            audit_lines = (root / 'audit.jsonl').read_bytes().splitlines()
            # Trailing JSONL may reflect a different crash boundary; report it.
            assert len(prediction_lines) >= len(rows) and len(audit_lines) >= len(rows)
            for index, (ordinal, event_id, prediction_raw, audit_raw) in enumerate(rows):
                event = selected[index]
                assert ordinal == index and event_id == event['event_id']
                prediction, audit = json.loads(prediction_raw), json.loads(audit_raw)
                assert json.loads(prediction_lines[index]) == prediction
                assert json.loads(audit_lines[index]) == audit
                assert prediction['sequence_id'] == audit['sequence_id'] == sequence
                assert prediction['frame_id'] == event['frame_id'] and audit['event_id'] == event_id
                assert prediction['box_reference_timestamp_us'] == event['reference_us']
                assert prediction['decision_timestamp_us'] == event['decision_us']
                assert prediction['previous_commit_sha256'] == previous_prediction
                assert audit['previous_audit_sha256'] == previous_audit
                claimed = prediction.pop('commit_sha256')
                assert digest(prediction) == claimed == audit['prediction_sha256']
                previous_prediction, previous_audit = claimed, digest(audit)
            maximum, observations, factor_count = 0.0, 0, 0
            for index, node, raw, raw_sha in db.execute('SELECT i,node_id,raw,sha FROM observations ORDER BY i'):
                assert index == observations and index < len(reference)
                expected = reference[index]
                assert expected['node_id'] == node
                raw_bytes = raw.encode() if isinstance(raw, str) else raw
                assert hashlib.sha256(raw_bytes).hexdigest() == raw_sha
                observation = json.loads(raw)
                assert observation['features'][141] == (observation['state_us'] - event_asset['origin_us_by_sequence'][sequence]) / 1e8
                pairs = db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p', (index,)).fetchall()
                assert [p for p, _ in pairs] == [-1] + expected['context_indices'][:-1]
                logits = expected['logits']
                assert logits and len(logits) == len(pairs) and all(math.isfinite(v) for v in logits)
                shift = max(logits)
                normalizer = shift + math.log(math.fsum(math.exp(v - shift) for v in logits))
                for (_, actual), logit in zip(pairs, logits):
                    target = logit - normalizer
                    assert math.isfinite(actual) and abs(actual - target) <= 1e-4 + 1e-4 * abs(target)
                    maximum = max(maximum, abs(actual - target))
                observations += 1
                factor_count += len(pairs)
            assert db.execute('SELECT count(*) FROM potentials').fetchone()[0] == factor_count
            if rows:
                assert json.loads(rows[-1][3])['observation_count'] == observations
        finally:
            db.close()
        assert digest_file(db_path) == before and digest_file(archive) == archive_sha
    return dict(kind='independent_visible_prefix_event_factor_diagnostic_v1', archive_sha256=archive_sha,
                rank=rank, sequence=sequence, events_visible=len(rows), expected_prefix_events=104,
                target_event103_visible=len(rows) == 104, observation_rows=observations,
                factor_values=factor_count, max_absolute_factor_difference=maximum, atol=1e-4, rtol=1e-4,
                visible_event_prediction_audit_chains_verified=True,
                registered_reference_bytes_verified=True, database_bytes_unchanged=True,
                recorded_configuration_model_and_schedule_bound=True,
                original_schedule_events=recorded_plan['expected_events'],
                sqlite_mode='immutable diagnostic, no journal recovery', sqlite_sidecars=sidecars,
                transaction_recovery_semantics_verified=not any(sidecars.values()),
                trailing_prediction_lines=len(prediction_lines)-len(rows),
                trailing_audit_lines=len(audit_lines)-len(rows),
                independent_branch_state_and_action_acceptance=False, scientific_acceptance=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--archive-sha256', required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--forward-dir', type=Path, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), 'preserve previous diagnostics'
    result = inspect(args.archive, args.archive_sha256, json.loads(args.plan.read_bytes()),
                     args.events, args.forward_dir, args.rank, args.sequence)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
