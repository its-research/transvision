"""Independently cross-check the stored 21-birth followup using SQLite joins.

This reuses only existing SHA-qualified identity-observation rows and GT frame
order. It performs no matching, replay, or causal attribution.
"""
from collections import Counter, defaultdict
import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
PAIR = DOC / 'E-fixed57-paired-existing-geometric-links-20261027/all57-existing-paired-M0-M4-geometric-links-correct-index-axes.json'
REVALIDATION = DOC / 'stage1-mechanism-evidence-revalidation-20261021T202912.json'
GT = BASE / 'artifacts/rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z/evaluator-only-ground-truth/ground-truth.jsonl'
EPISODES = BASE / 'artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
RESULT = HERE / 'fixed21-existing-observation-followup.json'
OUT = HERE / 'independent-sql-followup-crosscheck.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUT.exists()
    assert sha(PAIR) == '02ac87c682282fc70c500ba4574e663cd47bbfed389bd9eed871ee2227c172c6'
    assert sha(RESULT) == 'aae48d1fba8f632f57e495b97766ac1466a80e3fe1f3c0f3dddbcb8aa6e70750'
    assert sha(REVALIDATION) == '2815570632c225010e2ea2231f916055b71dd857842ed887b90ecf42e2b5c36b'
    assert sha(GT) == '94908e0010003b42a5ed2c35ccc894005fe8d40cadfe57653871bbd95e0a9a76'
    expected = json.loads(RESULT.read_bytes())
    pair = json.loads(PAIR.read_bytes())
    pins = json.loads(REVALIDATION.read_bytes())['files_read_back']
    frames, global_frames, per_sequence = {}, [], defaultdict(list)
    with GT.open('rb') as f:
        for raw in f:
            row = json.loads(raw)
            key = (row['sequence_id'], row['frame_id'])
            assert key not in frames
            frames[key] = (len(per_sequence[key[0]]), row['box_reference_timestamp_us'])
            per_sequence[key[0]].append(key[1])
            global_frames.append(key)
    assert len(global_frames) == 3316 and len(per_sequence) == 21
    sql = sqlite3.connect(':memory:')
    sql.executescript('''CREATE TABLE births(seed INTEGER, sequence TEXT, frame TEXT, ix INTEGER, ts INTEGER, track TEXT,
                         PRIMARY KEY(seed, sequence, track));
                         CREATE TABLE obs(seed INTEGER, method TEXT, sequence TEXT, frame TEXT, ix INTEGER, ts INTEGER,
                         gt TEXT, track TEXT, status TEXT, label TEXT, linehash TEXT,
                         PRIMARY KEY(seed, method, sequence, frame, gt));''')
    seed_sequences = defaultdict(set)
    for case in pair['cases']:
        sid, fid, seed = case['sequence_id'], case['frame_id'], case['seed']
        assert global_frames[case['frame_index']] == (sid, fid)
        for changed in case['changed_births']:
            if not changed['birth_acceptance_changed']:
                continue
            birth = changed['original_changed_birth']
            assert not birth['M0_birth'] and birth['M0_birth_track_id'] is None and birth['M4_birth_track_id']
            ix, ts = frames[(sid, fid)]
            sql.execute('INSERT INTO births VALUES(?,?,?,?,?,?)', (seed, sid, fid, ix, ts, birth['M4_birth_track_id']))
            seed_sequences[seed].add(sid)
    assert sql.execute('SELECT count(*) FROM births').fetchone()[0] == 21
    selected_tracks = {(s, sid, track) for s, sid, track in sql.execute('SELECT seed,sequence,track FROM births')}

    def read_stream(seed, method, filter_row):
        root = EPISODES / f'{method}-seed-{seed}' / 'full-native-audit'
        receipt, source = root / 'episode-receipt.json', root / 'identity-observations.jsonl'
        for path in (receipt, source):
            assert path.stat().st_size == pins[str(path)]['bytes'] and sha(path) == pins[str(path)]['sha256']
        rc = json.loads(receipt.read_bytes())
        assert rc['full_native_output_GT_diagnostic_alignment_verified'] and rc['original_strict_replay_pass']
        assert rc['output_files'][source.name]['sha256'] == sha(source)
        with source.open('rb') as f:
            for raw in f:
                row = json.loads(raw)
                if row['sequence_id'] not in seed_sequences[seed] or not filter_row(row):
                    continue
                key = (row['sequence_id'], row['frame_id'])
                assert (row['frame_index'], row['timestamp_us']) == frames[key]
                links = row['event_links']
                corr = links['actual_output_GT_correspondence']
                sql.execute('INSERT INTO obs VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                            (seed, method, row['sequence_id'], row['frame_id'], row['frame_index'], row['timestamp_us'],
                             row['GT_identity'], links['prediction_id'], corr['status'], row['label'],
                             hashlib.sha256(raw).hexdigest()))
        assert sha(source) == pins[str(source)]['sha256']

    for seed in (1337, 2027, 3407):
        read_stream(seed, 'M4', lambda row, s=seed: (s, row['sequence_id'], row['event_links']['prediction_id']) in selected_tracks)
    m4_rows = list(sql.execute("SELECT seed,sequence,frame,gt FROM obs WHERE method='M4'"))
    counterpart_keys = set(m4_rows)
    for seed in (1337, 2027, 3407):
        read_stream(seed, 'M0', lambda row, s=seed: (s, row['sequence_id'], row['frame_id'], row['GT_identity']) in counterpart_keys)
    sql.execute('CREATE INDEX m4_track_lookup ON obs(seed,method,sequence,track,ix)')
    results = {}
    for seed, sid, fid, ix, ts, track in sql.execute('SELECT seed,sequence,frame,ix,ts,track FROM births'):
        earlier = sql.execute("SELECT count(*) FROM obs WHERE seed=? AND method='M4' AND sequence=? AND track=? AND ix<?", (seed, sid, track, ix)).fetchone()[0]
        same = sql.execute("SELECT count(*) FROM obs WHERE seed=? AND method='M4' AND sequence=? AND track=? AND ix=?", (seed, sid, track, ix)).fetchone()[0]
        later = sql.execute('''SELECT a.frame,a.ix,a.ts,a.gt,a.status,a.label,a.linehash,
                                      b.status,b.label,b.track,b.linehash
                               FROM obs a LEFT JOIN obs b ON b.seed=a.seed AND b.method='M0'
                                  AND b.sequence=a.sequence AND b.frame=a.frame AND b.gt=a.gt
                               WHERE a.seed=? AND a.method='M4' AND a.sequence=? AND a.track=? AND a.ix>?
                               ORDER BY a.ix,a.gt''', (seed, sid, track, ix)).fetchall()
        assert all(x[4] == 'unique' for x in later) and len({x[1] for x in later}) == len(later)
        results[(seed, sid, track)] = {'prior': earlier, 'same': same, 'later': later, 'birth_index': ix, 'birth_ts': ts}

    first_counterpart = Counter()
    per_seed = defaultdict(Counter)
    for case in expected['cases']:
        key = (case['seed'], case['sequence_id'], case['M4_birth_track_id'])
        got = results[key]
        assert got['birth_index'] == case['birth_sequence_frame_index'] and got['birth_ts'] == case['birth_timestamp_us']
        assert got['prior'] == len(case['prior_existing_unique_GT_links'])
        assert got['same'] == len(case['birth_frame_existing_unique_GT_links']) == 0
        assert len(got['later']) == len(case['later_existing_unique_GT_links'])
        for actual, observed in zip(got['later'], case['later_existing_unique_GT_links']):
            (fid, ix, ts, gid, status, label, linehash, m0_status, m0_label, m0_track, m0_hash) = actual
            assert (fid, ix, ts, gid, label, linehash) == (observed['frame_id'], observed['frame_index'],
                    observed['timestamp_us'], observed['GT_identity'], observed['label'], observed['observation_line_sha256'])
            assert observed['frame_distance_from_birth'] == ix - got['birth_index']
            assert observed['elapsed_us_from_birth'] == ts - got['birth_ts']
            match = observed['M0_existing_observation_same_GT_and_frame']
            if match is None:
                assert m0_status is None
            else:
                assert (m0_status, m0_label, m0_track, m0_hash) == (match['correspondence_status'], match['label'],
                        match['prediction_id'], match['observation_line_sha256'])
        per_seed[case['seed']]['births'] += 1
        per_seed[case['seed']]['with_later_link'] += bool(got['later'])
        if got['later']:
            first_counterpart[got['later'][0][7] or 'observation_absent'] += 1
    assert len(results) == len(expected['cases']) == 21
    assert sum(bool(x['later']) for x in results.values()) == expected['births_with_later_existing_unique_GT_link'] == 8
    assert sum(x['prior'] > 0 for x in results.values()) == expected['births_with_prior_existing_unique_GT_link'] == 0
    assert dict(first_counterpart) == expected['first_later_link_M0_same_GT_same_frame_status']
    sql.close()
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'kind': 'independent_SQL_join_crosscheck_only',
              'verifier_sha256': sha(Path(__file__)), 'source_paired_report_sha256': sha(PAIR),
              'candidate_followup_sha256': sha(RESULT), 'GT_sha256': sha(GT),
              'seeds': [1337, 2027, 3407], 'births_checked': 21, 'entire_later_observation_lists_checked': True,
              'with_later_existing_unique_GT_link': 8, 'with_prior_link': 0,
              'first_link_M0_counterpart_status': dict(first_counterpart),
              'by_seed': {str(k): dict(v) for k, v in sorted(per_seed.items())},
              'independent_SQL_frame_and_source_comparison_passed': True,
              'geometric_correspondence_only_not_causal': True, 'no_new_matching_or_replay': True,
              'full_E_F_K_or_A_K_accepted': False}
    with OUT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'births': result['births_checked'],
                      'later_links': result['with_later_existing_unique_GT_link'],
                      'first_counterpart': result['first_link_M0_counterpart_status']}))


if __name__ == '__main__':
    main()
