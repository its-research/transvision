"""Read-only byte comparison supplement; no state recomputation is claimed."""
from pathlib import Path
import datetime
import hashlib
import json
import sqlite3
import tarfile

HERE = Path(__file__).resolve().parent
REPORT = HERE / 'fixed0002-event3-exact-support-and-claim-scope.json'
READBACK = HERE / 'independent-support-enumeration-readback.json'
OUT = HERE / 'selected-state-and-current-emission-byte-equivalence.json'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(REPORT) == 'd1fc82c3e675be1c760c22821d933f0b94b8010a0fcb01fc856501004b69859a'
    assert sha(READBACK) == '8b0b1bfd8ad308d9a8623cf16c3e73d39ee5b6e29d19c01fc0dc5f467d38c03e'
    r, check = json.loads(REPORT.read_bytes()), json.loads(READBACK.read_bytes())
    assert sha(HERE / 'audit_support.py') == r['entry_sha256']
    assert sha(HERE / 'independent_readback.py') == check['entry_sha256']
    database = next(Path(p) for p in r['source_sha256'] if p.endswith('/sequence-0.sqlite'))
    archive = next(Path(p) for p in r['source_sha256'] if p.endswith('.tar.gz'))
    for p in (database, archive):
        assert sha(p) == r['source_sha256'][str(p)]
    a = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
    with tarfile.open(archive, 'r:gz') as t:
        raw = t.extractfile('rank-2/0002/sequence-0.sqlite').read()
    assert hashlib.sha256(raw).hexdigest() == r['off_database_member_sha256']
    b = sqlite3.connect(':memory:'); b.deserialize(raw); del raw
    b.execute('PRAGMA query_only=ON')
    values, payloads, predictions = {}, {}, {}
    for side, db in (('main', a), ('off', b)):
        prediction, audit_raw = db.execute('SELECT prediction,audit FROM events WHERE ordinal=3').fetchone()
        audit = json.loads(audit_raw)
        s = next(x for x in audit['components'] if x['component'] == 39)
        branch = next(x for x in s['branches'] if x['handle'] == s['output_handle'])
        payload = db.execute('SELECT payload FROM pc39_states WHERE h=?', (s['output_handle'],)).fetchone()[0]
        payloads[side], predictions[side] = bytes(payload), bytes(prediction)
        values[side] = {'selected_handle': s['output_handle'], 'class_sha256': branch['sha256'],
                        'event3_audited_state_sha256': branch['state_sha256'],
                        'stored_prefix_state_payload_sha256': hashlib.sha256(payload).hexdigest(),
                        'stored_prefix_state_bytes': len(payload),
                        'emitted_predictions': len(json.loads(prediction)['predictions']),
                        'event3_audit_sha256': hashlib.sha256(audit_raw).hexdigest()}
        db.close()
    assert values['main']['class_sha256'] != values['off']['class_sha256']
    assert values['main']['event3_audited_state_sha256'] == values['off']['event3_audited_state_sha256']
    assert payloads['main'] == payloads['off'] and predictions['main'] == predictions['off']
    assert hashlib.sha256(predictions['main']).hexdigest() == r['current_prediction_sha256']
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'entry_sha256': sha(Path(__file__)),
              'finite_support_report_sha256': sha(REPORT), 'independent_readback_sha256': sha(READBACK),
              'both_original_source_files_full_SHA_rechecked': True,
              'sequence': '0002', 'event': 3, 'component': 39, 'sides': values,
              'different_selected_identity_history_classes': True,
              'audited_current_state_hashes_equal': True,
              'stored_prefix_state_payload_bytes_equal': True,
              'complete_current_emitted_prediction_bytes_equal': True,
              'new_9D_numerical_recomputation_or_ground_truth_evaluation': False,
              'current_output_recovery_or_quality_gain': False,
              'historical_class_recovery_witness_preserved': True,
              'full_F_or_A_K_accepted': False,
              'scope': 'Same fixed event. Compares original stored state bytes and audited state hashes, not a fresh 9D state oracle. Future effects and physical correctness are untested.'}
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps({'path': str(OUT), 'sha256': sha(OUT), 'current_predictions': values['main']['emitted_predictions'],
                      'stored_state_bytes': values['main']['stored_prefix_state_bytes'],
                      'current_output_recovery_or_quality_gain': False}))


if __name__ == '__main__':
    main()
