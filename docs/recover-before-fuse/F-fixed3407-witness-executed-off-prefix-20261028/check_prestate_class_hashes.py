"""Independently compare sealed class/state sets, ignoring allocated handles.

Class hashes identify algorithmic root classes, not physical object identities.
Global equality of this audit projection would still not certify identical
complete pre-event state, action space, or support membership.
"""
from pathlib import Path
import datetime
import hashlib
import json
import sqlite3
import tarfile

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
SOURCE = HERE / 'all17-existing-recovery-prestate-comparability.json'
OUT = HERE / 'independent-all17-prestate-class-state-crosscheck.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def view(audit, kind):
    values = []
    for c in audit['components']:
        if kind == 'active':
            rows = sorted((r['sha256'], float(r['log_weight']).hex()) for r in c['active'])
        else:
            rows = sorted((r['sha256'], r['state_sha256']) for r in c['branches'])
        values.append((c['component'], rows))
    return sorted(values)


def main():
    assert not OUT.exists()
    assert sha(SOURCE) == '86867ea12faf4b27e54fe9fc59b0e58d8621637743d1534f479564a4f5601258'
    report = json.loads(SOURCE.read_bytes())
    for path, digest in {**report['source_sha256'], **report['raw_source_sha256']}.items():
        assert sha(Path(path)) == digest
    records = []
    for result in report['results']:
        seq, rank = result['sequence'], result['rank']
        archive = DOC / f'recovery-off-3407-failed-output-readback-20261011/replay-rank{rank}.tar.gz'
        database = BASE / f'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank{rank}-unpack/rank-{rank}/{seq}/sequence-0.sqlite'
        with tarfile.open(archive, 'r:gz') as tar:
            audits = tar.extractfile(f'rank-{rank}/{seq}/audit.jsonl').read().splitlines()
            predictions = tar.extractfile(f'rank-{rank}/{seq}/predictions.jsonl').read().splitlines()
        db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            for event in result['recovery_events']:
                ordinal = event['ordinal']
                row = db.execute('SELECT prediction,audit FROM events WHERE ordinal=?', (ordinal - 1,)).fetchone()
                a, b = json.loads(row[1]), json.loads(audits[ordinal - 1])
                assert hashlib.sha256(row[1]).hexdigest() == result['checked_prefix_events'][ordinal - 1]['main_audit_sha256']
                assert hashlib.sha256(audits[ordinal - 1]).hexdigest() == result['checked_prefix_events'][ordinal - 1]['off_audit_sha256']
                assert (bytes(row[0]) == predictions[ordinal - 1]) == event['previous_prediction_bytes_equal']
                aa, ab, sa, sb = view(a, 'active'), view(b, 'active'), view(a, 'state'), view(b, 'state')
                state_maps = [dict(x) for x in (sa, sb)]
                active_maps = [dict(x) for x in (aa, ab)]
                components = sorted(set(state_maps[0]) | set(state_maps[1]))
                different_state = [c for c in components if state_maps[0].get(c) != state_maps[1].get(c)]
                different_active = [c for c in components if active_maps[0].get(c) != active_maps[1].get(c)]
                records.append({'sequence': seq, 'event': ordinal, 'previous_event': ordinal - 1,
                                'preceding_prediction_equal': event['previous_prediction_bytes_equal'],
                                'allocated_handles_ignored': True,
                                'global_active_class_weights_equal': aa == ab,
                                'global_branch_class_state_hash_sets_equal': sa == sb,
                                'different_branch_class_state_components': different_state,
                                'different_active_class_weight_components': different_active,
                                'equal_projection_would_not_prove_complete_state_equivalence': True})
        finally:
            db.close()
    assert len(records) == report['summary']['events'] == 17
    result = {'at': datetime.datetime.now().astimezone().isoformat(),
              'entry_sha256': sha(Path(__file__)), 'source_report': str(SOURCE), 'source_report_sha256': sha(SOURCE),
              'read_only_original_sources_and_report_SHA_rechecked': True,
              'all17_pre_event_audit_bytes_independently_crosschecked': True,
              'normalized_class_hash_scope': 'Original component IDs and class SHA, active float64 weights and state SHA. Allocated handles and array ordering ignored; these are not physical object IDs.',
              'events': records,
              'counts': {'events': len(records),
                         'previous_prediction_equal': sum(r['preceding_prediction_equal'] for r in records),
                         'active_class_weights_equal_ignoring_handles': sum(r['global_active_class_weights_equal'] for r in records),
                         'branch_class_state_sets_equal_ignoring_handles': sum(r['global_branch_class_state_hash_sets_equal'] for r in records)},
              'physical_quality_causal_benefit_and_complete_action_space_not_proven': True,
              'existing_same_state_algorithmic_witness_not_revoked': True,
              'new_replay_or_model_execution': False, 'A_K_complete': False}
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'path': str(OUT), 'sha256': sha(OUT), 'counts': result['counts']}))


if __name__ == '__main__':
    main()
