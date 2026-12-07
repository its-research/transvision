"""Join 21 already-established birth changes to existing downstream observations.

No GT matching, model inference, replay, or counterfactual is performed here.
An unlinked birth is an unknown, not a false positive. The paired runs do not
isolate later causal effects. Identical-looking track IDs across runs are not
treated as the same physical object.
"""
from collections import Counter, defaultdict
import datetime
import hashlib
import json
from pathlib import Path

BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
PAIR = DOC / 'E-fixed57-paired-existing-geometric-links-20261027/all57-existing-paired-M0-M4-geometric-links-correct-index-axes.json'
PAIR_READBACK = DOC / 'E-fixed57-paired-existing-geometric-links-20261027/paired-link-readback-and-claim-scope.json'
REVALIDATION = DOC / 'stage1-mechanism-evidence-revalidation-20261021T202912.json'
GT = BASE / 'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/evaluator-only-ground-truth/ground-truth.jsonl'
EPISODES = BASE / 'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
OUT = Path(__file__).resolve().parent / 'fixed21-existing-observation-followup.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(PAIR) == '02ac87c682282fc70c500ba4574e663cd47bbfed389bd9eed871ee2227c172c6'
    assert sha(PAIR_READBACK) == '6584b47e8f5f33202d91729170de13e30225b6010c01bb108984e2857381b831'
    assert sha(REVALIDATION) == '2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
    assert sha(GT) == '94908e0010003b42a5ed2c35ccc894005fe8d40cadfe57653871bbd95e0a9a76'
    paired = json.loads(PAIR.read_bytes())
    prior = json.loads(PAIR_READBACK.read_bytes())
    assert prior['paired_result']['sha256'] == sha(PAIR)
    assert paired['fixed_witnesses'] == 57 and paired['changed_birth_records'] == 120
    assert prior['actual_birth_acceptance_changed_records'] == 21
    assert prior['birth_acceptance_changes_with_existing_geometric_GT_links'] == 0
    pins = json.loads(REVALIDATION.read_bytes())['files_read_back']
    gt = {}
    per_sequence = defaultdict(list)
    with GT.open('rb') as f:
        for raw in f:
            frame = json.loads(raw)
            key = (frame['sequence_id'], frame['frame_id'])
            assert key not in gt
            gt[key] = {'local_index': len(per_sequence[key[0]]),
                       'timestamp_us': frame['box_reference_timestamp_us']}
            per_sequence[key[0]].append(key[1])
    assert len(gt) == 3316 and len(per_sequence) == 21

    births = []
    track_lookup = {}
    for case in paired['cases']:
        seed, sid, fid = case['seed'], case['sequence_id'], case['frame_id']
        assert seed in (1337, 2027, 3407) and (sid, fid) in gt
        for item in case['changed_births']:
            if not item['birth_acceptance_changed']:
                continue
            source = item['original_changed_birth']
            assert source['M0_birth'] is False and source['M0_birth_track_id'] is None
            track = source['M4_birth_track_id']
            assert isinstance(track, str) and track.startswith(sid + ':')
            assert item['original_M0_existing_geometric_links'] == []
            assert item['original_M4_existing_geometric_links'] == []
            key = (seed, sid, track)
            assert key not in track_lookup
            data = {'seed': seed, 'sequence_id': sid, 'birth_frame_id': fid,
                    'birth_global_frame_index': case['frame_index'],
                    'birth_sequence_frame_index': gt[(sid, fid)]['local_index'],
                    'birth_timestamp_us': gt[(sid, fid)]['timestamp_us'],
                    'M4_birth_track_id': track, 'node_index': source['node_index'],
                    'M0_birth': False, 'M4_birth': True,
                    'M0_prediction_commit_sha256': case['M0_prediction_commit_sha256'],
                    'M4_prediction_commit_sha256': case['M4_prediction_commit_sha256'],
                    'followup_native_frames_available': len(per_sequence[sid]) - gt[(sid, fid)]['local_index'] - 1,
                    'prior_existing_unique_GT_links': [], 'birth_frame_existing_unique_GT_links': [],
                    'later_existing_unique_GT_links': []}
            births.append(data)
            track_lookup[key] = data
    assert len(births) == 21 and len(track_lookup) == 21

    sources = []
    for seed in (1337, 2027, 3407):
        root = EPISODES / f'M4-seed-{seed}' / 'full-native-audit'
        receipt, source = root / 'episode-receipt.json', root / 'identity-observations.jsonl'
        for path in (receipt, source):
            pin = pins[str(path)]
            assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
            sources.append({'path': str(path), 'sha256': pin['sha256'], 'bytes': pin['bytes']})
        rc = json.loads(receipt.read_bytes())
        assert rc['full_native_output_GT_diagnostic_alignment_verified'] and rc['original_strict_replay_pass']
        assert rc['source_correspondence_is_geometric_diagnostic'] and not rc['causal_effect_identified']
        assert rc['input_sha256'][str(GT)] == sha(GT)
        assert rc['output_files'][source.name] == {'bytes': source.stat().st_size, 'sha256': pins[str(source)]['sha256']}
        with source.open('rb') as f:
            for raw in f:
                row = json.loads(raw)
                key = (seed, row['sequence_id'], row['event_links']['prediction_id'])
                if key not in track_lookup:
                    continue
                birth = track_lookup[key]
                frame = gt[(row['sequence_id'], row['frame_id'])]
                assert row['frame_index'] == frame['local_index'] and row['timestamp_us'] == frame['timestamp_us']
                corr = row['event_links']['actual_output_GT_correspondence']
                assert corr['status'] == 'unique' and corr['other'] == key[2]
                observed = {'frame_id': row['frame_id'], 'frame_index': row['frame_index'],
                            'timestamp_us': row['timestamp_us'], 'GT_identity': row['GT_identity'],
                            'label': row['label'], 'reason': row.get('reason'),
                            'prediction_commit_sha256': row['prediction_commit_sha256'],
                            'observation_line_sha256': hashlib.sha256(raw).hexdigest()}
                if row['frame_index'] < birth['birth_sequence_frame_index']:
                    birth['prior_existing_unique_GT_links'].append(observed)
                elif row['frame_index'] == birth['birth_sequence_frame_index']:
                    birth['birth_frame_existing_unique_GT_links'].append(observed)
                else:
                    birth['later_existing_unique_GT_links'].append(observed)
        assert sha(source) == pins[str(source)]['sha256']

    counterpart_keys = set()
    for birth in births:
        assert not birth['birth_frame_existing_unique_GT_links']
        rows = birth['later_existing_unique_GT_links']
        rows.sort(key=lambda x: (x['frame_index'], x['GT_identity']))
        assert len({x['frame_index'] for x in rows}) == len(rows)
        for x in rows:
            x['frame_distance_from_birth'] = x['frame_index'] - birth['birth_sequence_frame_index']
            x['elapsed_us_from_birth'] = x['timestamp_us'] - birth['birth_timestamp_us']
            assert x['frame_distance_from_birth'] > 0 and x['elapsed_us_from_birth'] >= 0
            counterpart_keys.add((birth['seed'], birth['sequence_id'], x['frame_id'], x['GT_identity']))

    counterparts = {}
    for seed in (1337, 2027, 3407):
        root = EPISODES / f'M0-seed-{seed}' / 'full-native-audit'
        receipt, source = root / 'episode-receipt.json', root / 'identity-observations.jsonl'
        for path in (receipt, source):
            pin = pins[str(path)]
            assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
            sources.append({'path': str(path), 'sha256': pin['sha256'], 'bytes': pin['bytes']})
        rc = json.loads(receipt.read_bytes())
        assert rc['full_native_output_GT_diagnostic_alignment_verified'] and rc['original_strict_replay_pass']
        assert rc['source_correspondence_is_geometric_diagnostic'] and not rc['causal_effect_identified']
        assert rc['input_sha256'][str(GT)] == sha(GT)
        assert rc['output_files'][source.name] == {'bytes': source.stat().st_size, 'sha256': pins[str(source)]['sha256']}
        with source.open('rb') as f:
            for raw in f:
                row = json.loads(raw)
                key = (seed, row['sequence_id'], row['frame_id'], row['GT_identity'])
                if key not in counterpart_keys:
                    continue
                assert key not in counterparts
                frame = gt[(row['sequence_id'], row['frame_id'])]
                assert row['frame_index'] == frame['local_index'] and row['timestamp_us'] == frame['timestamp_us']
                corr = row['event_links']['actual_output_GT_correspondence']
                counterparts[key] = {'correspondence_status': corr['status'], 'label': row['label'],
                                     'reason': row.get('reason'), 'prediction_id': row['event_links']['prediction_id'],
                                     'observation_line_sha256': hashlib.sha256(raw).hexdigest()}
        assert sha(source) == pins[str(source)]['sha256']

    first_counterpart = Counter()
    label_counts = Counter()
    seed_counts = defaultdict(Counter)
    for birth in births:
        later = birth['later_existing_unique_GT_links']
        seed_counts[birth['seed']]['births'] += 1
        seed_counts[birth['seed']]['births_with_later_link'] += bool(later)
        seed_counts[birth['seed']]['births_with_prior_link'] += bool(birth['prior_existing_unique_GT_links'])
        for x in later:
            key = (birth['seed'], birth['sequence_id'], x['frame_id'], x['GT_identity'])
            x['M0_existing_observation_same_GT_and_frame'] = counterparts.get(key)
            label_counts[x['label']] += 1
        if later:
            counterpart = later[0]['M0_existing_observation_same_GT_and_frame']
            first_counterpart[counterpart['correspondence_status'] if counterpart else 'observation_absent'] += 1
        birth['later_link_distinct_GT_identities'] = sorted({x['GT_identity'] for x in later})
        birth['any_existing_unique_GT_link_after_birth'] = bool(later)
        birth['followup_no_link_is_unknown'] = not bool(later)
    assert sum(x['births'] for x in seed_counts.values()) == 21
    summary = {'at': datetime.datetime.now().astimezone().isoformat(),
               'kind': 'fixed21_birth_changes_existing_geometric_observation_followup_only',
               'entry_sha256': sha(Path(__file__)), 'paired_case_sha256': sha(PAIR),
               'paired_readback_sha256': sha(PAIR_READBACK), 'revalidation_sha256': sha(REVALIDATION),
               'GT_stream_sha256': sha(GT), 'source_bindings': sources,
               'selection': 'All21 original M0-no-birth/M4-birth records, fixed before followup',
               'birth_records': len(births), 'birth_frame_unique_GT_links': 0,
               'births_with_later_existing_unique_GT_link': sum(x['any_existing_unique_GT_link_after_birth'] for x in births),
               'births_with_prior_existing_unique_GT_link': sum(bool(x['prior_existing_unique_GT_links']) for x in births),
               'first_later_link_M0_same_GT_same_frame_status': dict(first_counterpart),
               'all_later_M4_observation_labels': dict(label_counts),
               'by_seed': {str(k): dict(v) for k, v in sorted(seed_counts.items())}, 'cases': births,
               'followup_horizon': 'all available later frames in the original sequence; right-censored at sequence end',
               'new_GT_matching_replay_or_model_execution': False, 'GT_fed_to_inference': False,
               'geometric_links_are_physical_identity_or_recovery_truth': False,
               'no_link_is_false_positive': False, 'M0_M4_track_ids_assumed_same_physical_identity': False,
               'later_effect_causally_attributed_to_birth': False, 'official_metric_change_inferred': False,
               'full_E_F_K_or_A_K_accepted': False}
    with OUT.open('x') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    assert json.loads(OUT.read_bytes()) == summary
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'births': len(births),
                      'with_later_existing_unique_GT_link': summary['births_with_later_existing_unique_GT_link'],
                      'prior_links': summary['births_with_prior_existing_unique_GT_link'],
                      'M0_counterpart': dict(first_counterpart), 'by_seed': summary['by_seed']}))


if __name__ == '__main__':
    main()
