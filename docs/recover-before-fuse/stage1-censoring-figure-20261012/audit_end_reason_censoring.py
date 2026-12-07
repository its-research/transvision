"""Audit sealed observable error fragments without claiming complete durations."""
import collections
import hashlib
import json
from pathlib import Path

BASE = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-stage1-native-identity-episode-and-structural-chain-20261006T175705414418Z')
CAMPAIGN_SHA = '4ed67fc9ed7ea9fd2a6d3b31ca0e33aac577c27fb901642cb6a21285f869bb26'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit():
    campaign = BASE / 'campaign-receipt.json'
    require(digest(campaign) == CAMPAIGN_SHA, 'campaign byte mismatch')
    runs = json.loads(campaign.read_bytes())['results']
    expected = {'M1-all-unmatched'} | {f'{m}-seed-{s}' for m in ('M0', 'M2', 'M3', 'M4') for s in (1337, 2027, 3407)}
    require(len(runs) == 13 and {r['run_id'] for r in runs} == expected, 'incomplete run coverage')
    counts = collections.Counter()
    qualified = collections.Counter()
    excluded = []
    for run in runs:
        directory = BASE / run['run_id'] / 'full-native-audit'
        receipt = directory / 'episode-receipt.json'
        require(digest(receipt) == run['receipt_sha256'], 'receipt byte mismatch')
        binding = json.loads(receipt.read_bytes())
        path = directory / 'observed-error-episodes.json'
        spec = binding['output_files'][path.name]
        require(path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256'], 'episode byte mismatch')
        episodes = json.loads(path.read_bytes())['episodes']
        require(len(episodes) == binding['observed_error_episodes'], 'episode count mismatch')
        censored = 0
        for e in episodes:
            require(type(e['right_censored']) is bool, 'nonboolean censoring flag')
            require(e['observed_wrong_frames'] > 0 and len(e['event_links']) == e['observed_wrong_frames'], 'wrong-frame denominator mismatch')
            require(e['right_censored'] == (e['end_reason'] != 'correct'), 'end-reason censoring mismatch')
            censored += int(e['right_censored'])
            key = (e['end_reason'], e['right_censored'])
            counts[key] += 1
            if run['original_strict_replay_pass'] is True:
                qualified[key] += 1
        require(censored == binding['censored_error_episodes'], 'censored count mismatch')
        if run['original_strict_replay_pass'] is not True:
            excluded.append(run['run_id'])
    encode = lambda c: [{'end_reason': k[0], 'right_censored': k[1], 'count': v} for k, v in sorted(c.items())]
    return {'auditor_sha256': digest(Path(__file__)), 'campaign_sha256': CAMPAIGN_SHA,
            'all_runs': encode(counts), 'strict_pass_runs': encode(qualified),
            'excluded_from_qualified_pool': excluded, 'full_byte_and_count_checks_passed': True,
            'complete_duration_accepted': False, 'causal_recovery_accepted': False}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
