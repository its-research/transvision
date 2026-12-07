"""Read-only byte/coverage reconciliation; never run metric engines or experiments."""
import datetime
import hashlib
import json
import tarfile
from pathlib import Path

BASE = Path('/Volumes/Data/test/recover-before-fuse')
ART = BASE / 'artifacts'
OUT = Path(__file__).parent
METRICS = ART / 'rbf-stage1-independent-actual-metric-engines-20261006T173323145100Z'
EPISODES = ART / 'rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z'
STREAM = ART / 'rbf-stage1-all-thirteen-full-stream-provenance-20261006T170240089706Z'
NAME = 'rbf-stage1-complete-independent-metrics-and-observable-chain-archive-20261006T180302160083Z'
RESUME = ART / 'rbf-stage1-completed-evidence-same-Task-configured-file-server-resume-20261006T182325894616Z'
BOOT = ART / 'rbf-stage1-complete-nuscenes-paired-bootstrap-registered-archive-20261006T185325834913Z'
EXPECTED = {f'M{m}-seed-{s}' for m in (0, 2, 3, 4) for s in (1337, 2027, 3407)} | {'M1-all-unmatched'}
READS = {}


def digest(path):
    path = Path(path)
    key = str(path)
    if key not in READS:
        before = path.stat()
        h = hashlib.sha256()
        count = 0
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8 * 1024**2), b''):
                h.update(block)
                count += len(block)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), key
        assert count == after.st_size
        READS[key] = {'sha256': h.hexdigest(), 'bytes': count}
    return READS[key]['sha256']


def read(path):
    digest(path)
    return json.loads(Path(path).read_text())


def verify_archive(manifest_path, archive_path, receipt):
    manifest = read(manifest_path)
    assert digest(manifest_path) == receipt['artifacts']['manifest']['sha256']
    expected_archive = receipt['artifacts']['completed-independent-evidence']
    assert digest(archive_path) == expected_archive['sha256']
    assert Path(archive_path).stat().st_size == expected_archive['bytes']
    members = {r['member']: r for r in manifest['members']}
    assert len(members) == len(manifest['members'])
    seen = set()
    with tarfile.open(archive_path, 'r|gz') as archive:
        for member in archive:
            assert member.isfile() and member.name in members and member.name not in seen
            row = members[member.name]
            assert member.size == row['bytes']
            h = hashlib.sha256()
            count = 0
            with archive.extractfile(member) as f:
                for block in iter(lambda: f.read(8 * 1024**2), b''):
                    h.update(block)
                    count += len(block)
            assert count == row['bytes'] and h.hexdigest() == row['sha256'], member.name
            assert digest(row['path']) == row['sha256'], row['path']
            seen.add(member.name)
    assert seen == set(members)
    return {'task_id': receipt['task_id'], 'manifest': str(manifest_path),
            'archive': str(archive_path), 'members': len(seen),
            'uncompressed_bytes': sum(x['bytes'] for x in members.values()),
            'all_members_and_original_files_SHA_match': True}


def main():
    registered = read(RESUME / 'independent-readback-receipt.json')
    archives = [verify_archive(BASE / 'source-freezes' / NAME / 'manifest.json',
                              RESUME / 'independent-cloud-readback-completed-independent-evidence.gz', registered)]
    print('metrics/episodes archive and all original members verified', flush=True)
    mc = read(METRICS / 'campaign-receipt.json')
    ec = read(EPISODES / 'campaign-receipt.json')
    assert digest(METRICS / 'campaign-receipt.json') == registered['full_metrics_campaign_sha256']
    assert digest(EPISODES / 'campaign-receipt.json') == registered['full_observable_chain_campaign_sha256']
    mrows = {r['run_id']: r for r in mc['results']}
    erows = {r['run_id']: r for r in ec['results']}
    assert set(mrows) == set(erows) == EXPECTED
    cohorts = []
    sequence_counts = None
    for run in sorted(EXPECTED):
        mp = METRICS / run / 'actual-engine-receipt.json'
        ep = EPISODES / run / 'full-native-audit' / 'episode-receipt.json'
        m, e = read(mp), read(ep)
        assert digest(mp) == mrows[run]['receipt_sha256'] and digest(ep) == erows[run]['receipt_sha256']
        assert mrows[run]['exit_code'] == erows[run]['exit_code'] == 0
        assert m['run_id'] == e['run_id'] == run
        assert m['all_original_full_sequence_and_cohort_metrics_independently_reproduced'] is True
        assert m['actual_metric_engines_executed'] is True and m['models_executed'] is False
        assert m['max_absolute_metric_difference'] <= 1e-12
        assert m['full_native_frames'] == e['frames'] == 3316 and e['sequences'] == 21
        assert len(m['sequence_frame_counts']) == 21 and sum(m['sequence_frame_counts'].values()) == 3316
        if sequence_counts is None:
            sequence_counts = m['sequence_frame_counts']
        assert sequence_counts == m['sequence_frame_counts']
        assert set(m['actual_metrics']['trackeval']['car']['sequences']) == set(sequence_counts)
        strict = run != 'M3-seed-2027'
        assert m['strict_replay_pass'] is strict and e['original_strict_replay_pass'] is strict
        assert e['causal_effect_identified'] is False and e['physical_source_identity_proven'] is False
        for path, expected_sha in e['input_sha256'].items():
            assert digest(path) == expected_sha, path
        for filename, expected in e['output_files'].items():
            assert digest(ep.parent / filename) == expected['sha256'], filename
            assert (ep.parent / filename).stat().st_size == expected['bytes']
        metric_inputs = m['input_evidence']
        input_paths = {}
        for field, filename in [('predictions_sha256', 'predictions.jsonl'),
                                ('metrics_sha256', 'metrics.json'), ('report_sha256', 'report.json')]:
            matches = [Path(p) for p, h in e['input_sha256'].items()
                       if Path(p).name == filename and h == metric_inputs[field]]
            assert len(matches) == 1, (run, field, matches)
            input_paths[field] = matches[0]
        for field, path in input_paths.items():
            assert digest(path) == metric_inputs[field], str(path)
        original_report = read(input_paths['report_sha256'])
        assert original_report['status'] == 'completed' and original_report['paper_eligible'] is False
        cohorts.append({'run_id': run, 'sequences': 21, 'frames': 3316,
                        'metric_max_absolute_difference': m['max_absolute_metric_difference'],
                        'strict_replay_pass': strict, 'observable_episode_report_SHA_verified': True,
                        'metric_receipt': str(mp), 'episode_receipt': str(ep)})
    br = read(BOOT / 'independent-readback-receipt.json')
    archives.append(verify_archive(BOOT / 'independent-cloud-readback-manifest.json',
                                  BOOT / 'independent-cloud-readback-completed-evidence.tar.gz', br))
    bp = ART / 'rbf-stage1-nuscenes-complete-shared-bootstrap-after-admission-20261006T181425503427Z/actual-full-bootstrap'
    plan, bootstrap = read(bp / 'plan.json'), read(bp / 'bootstrap-receipt.json')
    assert plan['seed'] == 1337 and plan['draws'] == 10000
    assert plan['M3_all_raw_draws_retained_but_no_qualified_inference'] is True
    assert plan['seen_SPD_val_exploratory'] is True
    assert bootstrap['all13_complete_10000_sequence_draw_metrics_present'] is True
    assert digest(bp / 'bootstrap-receipt.json') == br['full_bootstrap_receipt_sha256']
    for path, expected_sha in bootstrap['full_input_sha256'].items():
        assert digest(path) == expected_sha, path
    stats = read(bp.parent / 'independent-statistics-output-readback.json')
    assert stats['all13_complete_draw_arrays_read_back'] is True
    assert stats['shape'] == [13, 10000, 15] and stats['intervals_checked'] == 105
    assert stats['maximum_difference'] <= stats['absolute_tolerance'] == 1e-12
    assert stats['full_K_or_paper_acceptance'] is False
    live_path = OUT / 'stage1-existing-metrics-live-registration-20261021.json'
    live = read(live_path)
    by_id = {t['task_id']: t for t in live['tasks']}
    for receipt in [registered, br]:
        current = by_id[receipt['task_id']]
        assert current['status'] == 'completed'
        for key, expected in receipt['artifacts'].items():
            assert current['artifacts'][key] == expected, (receipt['task_id'], key)
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    result = {'checked_at': stamp.isoformat(), 'kind': 'existing_stage1_metrics_byte_and_coverage_revalidation',
              'scope': 'Existing SPD seen-val car metric and observable-episode evidence; no new metric computation',
              'archives': archives, 'cohorts': cohorts, 'sequence_frame_counts': sequence_counts,
              'existing_13_config_metrics_revalidated': True, 'existing_13_config_observable_episodes_revalidated': True,
              'existing_nuscenes_10000_paired_draw_outputs_revalidated': True,
              'live_registration': str(live_path),
              'historical_statistics_output_checks': stats,
              'historical_upload_401_resolved_by_existing_same_task_readback': str(RESUME / 'independent-readback-receipt.json'),
              'strict_M3_seed2027_still_failed': True, 'M3_qualified_statistical_inference': False,
              'physical_source_identity_or_causal_effect_proven': False,
              'full_E_complete': False, 'full_K_complete': False, 'full_A_K_complete': False,
              'local_metric_engines_executed': False, 'remote_tasks_modified': False,
              'files_read_back': READS}
    p = OUT / ('stage1-existing-metrics-revalidation-' + stamp.strftime('%Y%m%dT%H%M%S') + '.json')
    with p.open('x') as f:
        json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps({'record': str(p), 'cohorts': len(cohorts), 'files': len(READS), 'all_checks_passed': True}), flush=True)


if __name__ == '__main__':
    main()
