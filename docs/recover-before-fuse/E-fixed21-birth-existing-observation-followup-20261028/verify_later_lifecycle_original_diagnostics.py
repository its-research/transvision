"""Check every selected later lifecycle record against original diagnostics.

This is a read-only consistency check, not a replay or a causal attribution.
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
EPISODES = BASE / 'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
REVALIDATION = DOC / 'stage1-mechanism-evidence-revalidation-20261021T202912.json'
LIFECYCLE = HERE / 'fixed21-original-lifecycle-anchors.json'
ANCHORS = HERE / 'original-diagnostic-birth-anchor-crosscheck.json'
OUT = HERE / 'original-diagnostic-later-lifecycle-crosscheck.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(LIFECYCLE) == 'b32dff56c8105e70accd3c3c2644e62ac39b257c4f66d471f15114366b19a5a2'
    assert sha(ANCHORS) == '549495f055acbd8ffe15996c947ad5bbdec4061f05069e6a29cb29a2f9fc1c80'
    assert sha(REVALIDATION) == '2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
    lifecycle = json.loads(LIFECYCLE.read_bytes())
    anchors = json.loads(ANCHORS.read_bytes())
    assert anchors['M0_original_birth_rejection_events_verified'] == anchors['M4_original_birth_events_verified'] == 21
    pins = json.loads(REVALIDATION.read_bytes())['files_read_back']
    wanted = defaultdict(list)
    events_by_type = Counter()
    tracks = set()
    for case in lifecycle['cases']:
        track_key = (case['seed'], case['sequence_id'], case['M4_birth_track_id'])
        assert track_key not in tracks
        tracks.add(track_key)
        for event in case['M4_later_lifecycle_for_track']:
            assert event['frame_index'] > case['birth_frame_index'] and event['track_id'] == case['M4_birth_track_id']
            key = (case['seed'], case['sequence_id'], event['frame_id'])
            wanted[key].append(event)
            events_by_type[event['event']] += 1
    assert len(tracks) == 21 and dict(events_by_type) == lifecycle['M4_later_track_event_counts']
    checked = Counter()
    source_kind = Counter()
    seen_frames = set()
    source_records = []
    for seed in (1337, 2027, 3407):
        receipt = EPISODES / f'M4-seed-{seed}' / 'full-native-audit/episode-receipt.json'
        assert sha(receipt) == pins[str(receipt)]['sha256']
        receipt_json = json.loads(receipt.read_bytes())
        paths = [Path(x) for x in receipt_json['input_sha256'] if x.endswith('/diagnostics.jsonl.gz')]
        assert len(paths) == 1
        source = paths[0]
        expected_sha = receipt_json['input_sha256'][str(source)]
        assert sha(source) == expected_sha
        frame_count = 0
        with gzip.open(source, 'rt', encoding='utf-8') as f:
            for line in f:
                frame = json.loads(line)
                frame_count += 1
                key = (seed, frame['sequence_id'], frame['frame_id'])
                if key not in wanted:
                    continue
                assert key not in seen_frames
                seen_frames.add(key)
                # The frozen auditor writes both original events and temporal
                # assignments. An assignment's own event key overrides its
                # inserted 'actual_temporal_assignment' default.
                original = defaultdict(Counter)
                for x in frame['events']:
                    original[(x['event'], x.get('node_index'), x.get('track_id'))]['events'] += 1
                for x in frame['temporal_assignments']:
                    original[(x.get('event', 'actual_temporal_assignment'), x.get('node_index'), x.get('track_id'))]['temporal_assignments'] += 1
                for event in wanted[key]:
                    ident = (event['event'], event['node_index'], event['track_id'])
                    available = original[ident]
                    assert sum(available.values()) > 0
                    kinds = [name for name, count in available.items() if count]
                    source_kind[kinds[0] if len(kinds) == 1 else 'events_or_temporal_ambiguous'] += 1
                    available[kinds[0]] -= 1
                    assert event['prediction_commit_sha256'] == frame['prediction_commit_sha256']
                    assert event['diagnostic_commit_sha256'] == frame['diagnostic_commit_sha256']
                    checked[event['event']] += 1
        assert frame_count == 3316 and sha(source) == expected_sha
        source_records.append({'seed': seed, 'path': str(source), 'sha256': expected_sha,
                               'frame_records': frame_count, 'receipt_sha256': sha(receipt)})
    assert seen_frames == set(wanted) and checked == events_by_type
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'kind': 'selected_existing_lifecycle_against_original_diagnostics_only',
              'entry_sha256': sha(Path(__file__)), 'lifecycle_sha256': sha(LIFECYCLE),
              'birth_anchor_readback_sha256': sha(ANCHORS), 'source_bindings': source_records,
              'selected_tracks': len(tracks), 'unique_original_frames': len(seen_frames),
              'selected_later_event_count': sum(checked.values()), 'events_checked_by_kind': dict(checked),
              'matched_original_source_list': dict(source_kind),
              'every_selected_original_event_and_frame_commit_matched': True,
              'no_new_matching_replay_or_model_execution': True, 'causal_effect_identified': False,
              'full_E_F_K_or_A_K_accepted': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT),
                      'events_checked': sum(checked.values()), 'by_kind': dict(checked)}))


if __name__ == '__main__':
    main()
