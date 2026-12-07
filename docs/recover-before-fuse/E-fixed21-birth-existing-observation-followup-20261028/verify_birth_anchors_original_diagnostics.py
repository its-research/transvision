"""Independently verify 21 paired birth anchors against original diagnostics.

Only read existing frozen streams and compare exact stored event fields and
commitments. No replay, GT matching, or inference is performed.
"""
from collections import Counter, defaultdict
import datetime
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
REVALIDATION = DOC / 'stage1-mechanism-evidence-revalidation-20261021T202912.json'
EPISODES = BASE / 'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
FOLLOWUP = HERE / 'fixed21-existing-observation-followup.json'
LIFECYCLE = HERE / 'fixed21-original-lifecycle-anchors.json'
OUT = HERE / 'original-diagnostic-birth-anchor-crosscheck.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(FOLLOWUP) == 'aae48d1fba8f632f57e495b97766ac1466a80e3fe1f3c0f3dddbcb8aa6e70750'
    assert sha(LIFECYCLE) == 'b32dff56c8105e70accd3c3c2644e62ac39b257c4f66d471f15114366b19a5a2'
    assert sha(REVALIDATION) == '2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
    life = json.loads(LIFECYCLE.read_bytes())
    assert life['M4_same_frame_matching_birth_event_count'] == 21
    assert life['M0_same_frame_node_event_counts'] == {'birth_rejected_score': 21}
    pins = json.loads(REVALIDATION.read_bytes())['files_read_back']
    wanted = defaultdict(list)
    for case in life['cases']:
        wanted[(case['seed'], case['sequence_id'], case['birth_frame_id'])].append(case)
    assert sum(len(v) for v in wanted.values()) == 21
    results = {}
    sources = []
    for seed in (1337, 2027, 3407):
        for method in ('M0', 'M4'):
            receipt = EPISODES / f'{method}-seed-{seed}' / 'full-native-audit/episode-receipt.json'
            assert sha(receipt) == pins[str(receipt)]['sha256']
            data = json.loads(receipt.read_bytes())
            assert data['original_strict_replay_pass'] and data['full_native_output_GT_diagnostic_alignment_verified']
            paths = [Path(path) for path in data['input_sha256'] if path.endswith('/diagnostics.jsonl.gz')]
            assert len(paths) == 1
            source = paths[0]
            digest = data['input_sha256'][str(source)]
            assert sha(source) == digest
            event_count = 0
            with gzip.open(source, 'rt', encoding='utf-8') as f:
                for line in f:
                    frame = json.loads(line)
                    event_count += 1
                    key = (seed, frame['sequence_id'], frame['frame_id'])
                    if key not in wanted:
                        continue
                    for case in wanted[key]:
                        expected_commit = case[method + '_prediction_commit_sha256']
                        assert frame['prediction_commit_sha256'] == expected_commit
                        lifecycle = (case['M4_same_frame_birth_lifecycle'] if method == 'M4'
                                     else case['M0_same_frame_node_lifecycle'])
                        assert len(lifecycle) == 1
                        anchor = lifecycle[0]
                        assert anchor['prediction_commit_sha256'] == frame['prediction_commit_sha256']
                        assert anchor['diagnostic_commit_sha256'] == frame['diagnostic_commit_sha256']
                        expected_event = 'birth' if method == 'M4' else 'birth_rejected_score'
                        expected_track = case['M4_birth_track_id'] if method == 'M4' else None
                        matches = [event for event in frame['events']
                                   if event['event'] == expected_event and event.get('node_index') == case['node_index']
                                   and event.get('track_id') == expected_track]
                        assert len(matches) == 1 and anchor['event'] == expected_event
                        identifier = (seed, case['sequence_id'], case['birth_frame_id'], case['node_index'], method)
                        assert identifier not in results
                        results[identifier] = {'prediction_commit_sha256': frame['prediction_commit_sha256'],
                                               'diagnostic_commit_sha256': frame['diagnostic_commit_sha256'],
                                               'original_event': matches[0]}
            assert event_count == 3316 and sha(source) == digest
            sources.append({'seed': seed, 'method': method, 'path': str(source), 'sha256': digest,
                            'original_frame_records': event_count, 'receipt_sha256': sha(receipt)})
    assert len(results) == 42
    counts = Counter(identifier[-1] for identifier in results)
    assert counts == {'M0': 21, 'M4': 21}
    report = {'at': datetime.datetime.now().astimezone().isoformat(), 'kind': 'original_diagnostic_anchor_readback_only',
              'entry_sha256': sha(Path(__file__)), 'lifecycle_report_sha256': sha(LIFECYCLE),
              'followup_sha256': sha(FOLLOWUP), 'sources': sources, 'original_frames_per_stream': 3316,
              'fixed_birth_records': 21, 'M0_original_birth_rejection_events_verified': counts['M0'],
              'M4_original_birth_events_verified': counts['M4'], 'all_42_diagnostic_and_prediction_commits_match': True,
              'original_event_bytes': [{'seed': key[0], 'sequence_id': key[1], 'frame_id': key[2],
                                        'node_index': key[3], 'method': key[4], **value}
                                       for key, value in sorted(results.items())],
              'no_new_GT_matching_replay_or_inference': True, 'later_causal_effect_proven': False,
              'physical_identity_or_recovery_truth_proven': False, 'full_E_F_K_or_A_K_accepted': False}
    with OUT.open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    assert json.loads(OUT.read_bytes()) == report
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'original_frames_each': event_count,
                      'M0_anchors': counts['M0'], 'M4_anchors': counts['M4']}))


if __name__ == '__main__':
    main()
