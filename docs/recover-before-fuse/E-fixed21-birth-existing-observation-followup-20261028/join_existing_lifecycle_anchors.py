"""Bind fixed 21 birth differences to original stored lifecycle events.

All data are existing evaluator-only diagnostics. This is not a new match,
replay, a causal intervention, or proof that no later GT link means a false
positive. The immutable receipt pins the complete lifecycle stream.
"""
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
REVALIDATION = DOC / 'stage1-mechanism-evidence-revalidation-20261021T202912.json'
EPISODES = BASE / 'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
FOLLOWUP = HERE / 'fixed21-existing-observation-followup.json'
CROSSCHECK = HERE / 'independent-sql-followup-crosscheck.json'
OUT = HERE / 'fixed21-original-lifecycle-anchors.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(FOLLOWUP) == 'aae48d1fba8f632f57e495b97766ac1466a80e3fe1f3c0f3dddbcb8aa6e70750'
    assert sha(CROSSCHECK) == 'd66866598dcadffdaf796d5b642faa680dadff35bad88cbc3c126b262ebdae62'
    assert sha(REVALIDATION) == '2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
    follow = json.loads(FOLLOWUP.read_bytes())
    cross = json.loads(CROSSCHECK.read_bytes())
    assert cross['independent_SQL_frame_and_source_comparison_passed'] and cross['births_checked'] == 21
    pins = json.loads(REVALIDATION.read_bytes())['files_read_back']
    cases = []
    by_track = {}
    by_node = {}
    for item in follow['cases']:
        case = {'seed': item['seed'], 'sequence_id': item['sequence_id'],
                'birth_frame_id': item['birth_frame_id'], 'birth_frame_index': item['birth_sequence_frame_index'],
                'node_index': item['node_index'], 'M4_birth_track_id': item['M4_birth_track_id'],
                'M0_prediction_commit_sha256': item['M0_prediction_commit_sha256'],
                'M4_prediction_commit_sha256': item['M4_prediction_commit_sha256'],
                'existing_later_unique_GT_link': item['any_existing_unique_GT_link_after_birth'],
                'M0_same_frame_node_lifecycle': [], 'M4_same_frame_birth_lifecycle': [],
                'M4_prior_lifecycle_for_track': [], 'M4_later_lifecycle_for_track': []}
        tkey = (item['seed'], item['sequence_id'], item['M4_birth_track_id'])
        nkey = (item['seed'], item['sequence_id'], item['birth_frame_id'], item['node_index'])
        assert tkey not in by_track and nkey not in by_node
        cases.append(case)
        by_track[tkey] = by_node[nkey] = case
    assert len(cases) == 21
    sources = []
    for seed in (1337, 2027, 3407):
        for method in ('M0', 'M4'):
            root = EPISODES / f'{method}-seed-{seed}' / 'full-native-audit'
            receipt, source = root / 'episode-receipt.json', root / 'lifecycle-links.jsonl'
            pin = pins[str(receipt)]
            assert receipt.stat().st_size == pin['bytes'] and sha(receipt) == pin['sha256']
            rc = json.loads(receipt.read_bytes())
            expected = rc['output_files'][source.name]
            assert rc['original_strict_replay_pass'] and rc['full_native_output_GT_diagnostic_alignment_verified']
            assert source.stat().st_size == expected['bytes']
            relevant = [c for c in cases if c['seed'] == seed]
            markers = tuple({(c['M4_birth_track_id'] if method == 'M4' else c['birth_frame_id']).encode() for c in relevant})
            h = hashlib.sha256()
            with source.open('rb') as f:
                for raw in f:
                    h.update(raw)
                    if not any(marker in raw for marker in markers):
                        continue
                    row = json.loads(raw)
                    if method == 'M4':
                        key = (seed, row['sequence_id'], row.get('track_id'))
                        if key not in by_track:
                            continue
                        case = by_track[key]
                    else:
                        key = (seed, row['sequence_id'], row['frame_id'], row.get('node_index'))
                        if key not in by_node:
                            continue
                        case = by_node[key]
                    assert row['causal_effect_identified'] is False
                    selected = {'event': row['event'], 'frame_id': row['frame_id'],
                                'frame_index': row['frame_index'], 'timestamp_us': row['timestamp_us'],
                                'node_index': row.get('node_index'), 'track_id': row.get('track_id'),
                                'prediction_commit_sha256': row['prediction_commit_sha256'],
                                'diagnostic_commit_sha256': row['diagnostic_commit_sha256'],
                                'line_sha256': hashlib.sha256(raw).hexdigest()}
                    if method == 'M0':
                        assert row['prediction_commit_sha256'] == case['M0_prediction_commit_sha256']
                        assert row['frame_index'] == case['birth_frame_index']
                        case['M0_same_frame_node_lifecycle'].append(selected)
                    elif row['frame_index'] < case['birth_frame_index']:
                        case['M4_prior_lifecycle_for_track'].append(selected)
                    elif row['frame_index'] == case['birth_frame_index']:
                        assert row['frame_id'] == case['birth_frame_id']
                        assert row['prediction_commit_sha256'] == case['M4_prediction_commit_sha256']
                        if row['event'] == 'birth' and row.get('node_index') == case['node_index']:
                            case['M4_same_frame_birth_lifecycle'].append(selected)
                    else:
                        case['M4_later_lifecycle_for_track'].append(selected)
            assert h.hexdigest() == expected['sha256']
            sources.append({'seed': seed, 'method': method, 'path': str(source),
                            'sha256': expected['sha256'], 'bytes': expected['bytes'],
                            'original_receipt_sha256': pin['sha256']})

    m0_events = Counter()
    m4_later = Counter()
    for case in cases:
        m0_events.update(x['event'] for x in case['M0_same_frame_node_lifecycle'])
        m4_later.update(x['event'] for x in case['M4_later_lifecycle_for_track'])
    result = {'at': datetime.datetime.now().astimezone().isoformat(),
              'kind': 'fixed21_existing_lifecycle_anchors_not_causal',
              'entry_sha256': sha(Path(__file__)), 'followup_sha256': sha(FOLLOWUP),
              'independent_followup_crosscheck_sha256': sha(CROSSCHECK), 'source_bindings': sources,
              'births': 21,
              'M4_same_frame_matching_birth_event_count': sum(bool(x['M4_same_frame_birth_lifecycle']) for x in cases),
              'M4_tracks_with_prior_lifecycle_record': sum(bool(x['M4_prior_lifecycle_for_track']) for x in cases),
              'M0_same_frame_node_event_counts': dict(m0_events), 'M4_later_track_event_counts': dict(m4_later),
              'cases': cases, 'selection_unchanged': True,
              'new_matching_or_model_replay': False, 'causal_effect_identified': False,
              'track_IDs_not_cross_run_physical_identity': True, 'no_link_is_false_positive': False,
              'full_E_F_K_or_A_K_accepted': False}
    with OUT.open('x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    assert json.loads(OUT.read_bytes()) == result
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT),
                      'births': result['births'], 'M4_birth_anchors': result['M4_same_frame_matching_birth_event_count'],
                      'M4_prior_track_records': result['M4_tracks_with_prior_lifecycle_record'],
                      'M0_node_events': dict(m0_events), 'M4_later_events': dict(m4_later)}))


if __name__ == '__main__':
    main()
