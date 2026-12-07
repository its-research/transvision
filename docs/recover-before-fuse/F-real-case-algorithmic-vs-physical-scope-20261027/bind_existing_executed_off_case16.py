"""Read-only binding of the fixed train witness to an already executed off prefix.

Reuses existing independent checks; does not execute a replay, numerical oracle,
GT matcher, database write or journal recovery.
"""
from pathlib import Path
import datetime
import hashlib
import json
import tarfile

B = Path('/Volumes/Data/test/recover-before-fuse')
D = B / 'local-workspace/transvision/docs/recover-before-fuse'
O = D / 'recovery-off-3407-failed-output-readback-20261011'
C = B / 'seed3407-protocol-eligible-witness-0001-16-20261025'
OUT = Path(__file__).resolve().parent / 'existing-executed-off-case16-binding-with-output-commits.json'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

pins = {
    'registered-byte-readback.json': '4d98cf6b75bd36f8505abe411505d9f6d1ca3156ef860118b24dcf1a8bc2c23e',
    'fresh-state-prefix-summary.json': '4430d05b2058395c59361448177f8c2b6763dd01dca1fe1cfd8a6c1f1d3267ee',
    'restricted-structure-prefix-summary.json': 'ce387836a8ca1f3bb79a2fede5f17ba50021df7b185f6daf3ee2b17d44aed6af',
    'restricted-action-prefix-summary.json': 'd9fe8abfe4afdf8bb5806a5edc621e4678221948bf0f2493d6dbc74a3f07b28f',
    'main-off-plan-source-comparison.json': 'aacc2198f6ef1cff13925c28aea8816474441104151e0666bd8ff5bed0945d96',
    'scorer-binding-digest-reconciliation.json': '969afc89b37dbdde421e7772164ce443790dae897ac0815e34dcad697681d9d8',
    'cache-binding-digest-reconciliation.json': 'ae8e6df3d52d344d8ea9d7a269edc0edab3bf210dbe2cc2a4bb09ffb25423d6c',
    'archived-plan-and-schedule-binding.json': 'a7e3b25fc4a3bd65ba041a5cdd00941ae67a6e9b228a2b7234ec421e273838e3',
    'sealed-event-audit-chains.json': 'a14d643167fe5380945b439d6189c1b5afdcc35e4ffec5c54e85c8989cef38b4',
    'sealed-prefix-GT-geometric-comparison.json': '2875608ca81c5244d3f84d6a253a295bbd88beb3e5dfd986c715b6aba8545050',
}
sources = []
reports = {}
for name, expected in pins.items():
    p = O / name
    assert digest(p) == expected, name
    sources.append({'path': str(p), 'bytes': p.stat().st_size, 'sha256': expected})
    reports[name] = json.loads(p.read_bytes())

archive = O / 'replay-rank1.tar.gz'
assert digest(archive) == 'e680b5b1517d28a3adb77614dfd86918011fdad51e7f7ea81e41748747b37a56'
member_pins = {
    'audit.jsonl': '7421bf59d0ff9521d435f34bdf9a5985bb9cc9aacc20b5f84f92516d8b37ed32',
    'predictions.jsonl': '94b19a1a2f913f4476a1af66fbace7738fcbd78173f6d3ca121b1d4909b2f042',
    'sequence-0.sqlite': '7dd42a21607def3753f2d39df3de7a14e7fdf0062f48c86f0b24307858f335e7',
    'plan.json': 'efbd7ea14dbf945b1fb335902a3a7fe58c944688afa50092236bde1cfcb21839',
}
selected = {}
members = []
with tarfile.open(archive, 'r:gz') as t:
    inventory = t.getmembers()
    assert {m.name for m in inventory if m.isfile()} == {'rank-1/0001/' + n for n in member_pins}
    for name, expected in member_pins.items():
        m = t.getmember('rank-1/0001/' + name)
        h = hashlib.sha256()
        f = t.extractfile(m)
        if name.endswith('.jsonl'):
            count = 0
            for i, line in enumerate(f):
                h.update(line)
                if i == 16:
                    selected[name] = {'object': json.loads(line), 'raw_line_sha256': hashlib.sha256(line).hexdigest(), 'no_newline_sha256': hashlib.sha256(line.rstrip(b'\n')).hexdigest()}
                count += 1
            assert count == 114
        else:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        assert h.hexdigest() == expected, name
        members.append({'member': m.name, 'bytes': m.size, 'sha256': expected})

pair_path = D / 'F-real-prefix-main-off-decision-pairing-20261020.json'
pair = next(r for r in json.loads(pair_path.read_bytes())['events'] if r['sequence'] == '0001' and r['event_ordinal'] == 16)
main_path = C / 'event16-audit.json'
main = json.loads(main_path.read_bytes())
off = selected['audit.jsonl']['object']
assert digest(main_path) == pair['main_audit_sha256'] == 'd22278142a17a75a17aa25a9e4d4200a8c8ecb92586da61e8c51e8e504b37453'
assert selected['audit.jsonl']['no_newline_sha256'] == pair['off_audit_sha256']
assert main['event_id'] == off['event_id'] == pair['event_id'] == 'original-paired-train-v1:0001:000227'
assert main['decision_indices'] == off['decision_indices']
mc = next(c for c in main['components'] if c['component'] == 60)
oc = next(c for c in off['components'] if c['component'] == 60)
assert mc['decision'] == pair['main_decision'] and oc['decision'] == pair['off_decision']
assert mc['output_sha256'] != oc['output_sha256']
main_prediction_path = C / 'event16-prediction.json'
assert digest(main_prediction_path) == '2349208fb9d5245b38d5af81406bdfa086b2269cf0b350dd9641ebd08736cdeb'
main_prediction = json.loads(main_prediction_path.read_bytes())
off_prediction = selected['predictions.jsonl']['object']
assert main_prediction['frame_id'] == off_prediction['frame_id'] == '000227'
assert main_prediction['sequence_id'] == off_prediction['sequence_id']
assert main_prediction['decision_timestamp_us'] == off_prediction['decision_timestamp_us'] == 1626155288781846
assert main['prediction_sha256'] == main_prediction['commit_sha256']
assert off['prediction_sha256'] == off_prediction['commit_sha256']
assert main_prediction != off_prediction
plan = next(r for r in reports['main-off-plan-source-comparison.json']['results'] if r['sequence'] == '0001')
assert plan['cache_schedule_model_and_scorer_signature_equal'] is True
accepted = {}
for name in ('fresh-state-prefix-summary.json', 'restricted-structure-prefix-summary.json', 'restricted-action-prefix-summary.json'):
    r = next(r for r in reports[name]['ranks'] if r['rank'] == 1)
    assert r['status'] == 'passed' and r['result']['events'] == 114
    assert r['result']['database_sha256'] == member_pins['sequence-0.sqlite']
    assert r['result']['atol'] == r['result']['rtol'] == 1e-8
    accepted[name] = r
geom = next(r for r in reports['sealed-prefix-GT-geometric-comparison.json']['results'] if r['sequence'] == '0001')
geom = next(e for e in geom['events'] if e['event'] == 16)
assert geom['frame'] == '000227'
witness_path = C / 'independent-frontier-to-output-witness.json'
assert digest(witness_path) == '14bfc97c6bbab52977ad9b50d3a5030154d86d3840727620faa905283c909022'
witness = json.loads(witness_path.read_bytes())
assert witness['prior_frontier_cover_count'] == 1 and witness['selected_current_handle'] == 2831
assert witness['supplied_train_frontier_to_current_legal_output_witness'] is True
result = {
    'at': datetime.datetime.now().astimezone().isoformat(), 'seed': 3407, 'sequence': '0001', 'event': 16, 'component': 60,
    'main_task': 'daaefc04aa844cb3984f7b1237bc8c23', 'off_task': '7cd0fdee614e4c92965438a159280d61',
    'off_task_historical_terminal': 'failed_preserved',
    'off_archive': {'path': str(archive), 'bytes': archive.stat().st_size, 'sha256': digest(archive), 'members': members},
    'existing_independent_prefix_checks_reused': accepted, 'provenance_sources': sources,
    'pairing_report': {'path': str(pair_path), 'sha256': digest(pair_path)},
    'fixed_main_witness': {'path': str(witness_path), 'sha256': digest(witness_path)},
    'actual_executed_prefix_pair_bound': True,
    'actual_event_pair': pair,
    'off_event_raw_line_sha256': selected['audit.jsonl']['raw_line_sha256'],
    'off_event_without_line_terminator_sha256': selected['audit.jsonl']['no_newline_sha256'],
    'actual_prediction_commits': {'main': main_prediction['commit_sha256'], 'off': off_prediction['commit_sha256'], 'same_frame_and_decision_time': True, 'each_commit_bound_to_its_audit': True, 'outputs_differ': True, 'main_prediction_path': str(main_prediction_path), 'main_prediction_file_sha256': digest(main_prediction_path), 'off_prediction_raw_line_sha256': selected['predictions.jsonl']['raw_line_sha256']},
    'existing_actual_prefix_geometric_diagnostic': geom,
    'separate_same_state_saved_fallback_control': {'path': str(C / 'complete-limited-case-evidence-index.json'), 'sha256': digest(C / 'complete-limited-case-evidence-index.json'), 'actual_off_prefix_is_this_control': False},
    'scope': 'Fixed supplied-train case bound to previously executed, independently checked 114-event recovery-off prefix; no new replay or numeric checking.',
    'limitations': ['Actual off uses a different historically restricted support; conditional risks are not same-support risk comparisons.', 'Actual main/off trajectories do not isolate the immediate saved-branch intervention.', 'Single-frame geometric matching is not official FP/FN or physical identity correctness.', 'Failed off cohort remains incomplete; this binding does not accept full recovery-off or full F.'],
    'new_numeric_oracle_executed': False, 'new_GT_matching': False, 'journal_recovered': False,
    'same_resource_comparison_accepted': False, 'recovery_advantage_proven': False,
    'full_F_accepted': False, 'full_A_K_accepted': False, 'teacher_modified': False,
}
with OUT.open('x') as f:
    json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')
print(json.dumps({'output': str(OUT), 'sha256': digest(OUT), 'existing_executed_pair_bound': True, 'full_F_accepted': False}))
