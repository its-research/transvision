"""Read sealed observable episodes; retain censoring and causal boundaries."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(base, campaign_sha256):
    base = Path(base)
    campaign = base / 'campaign-receipt.json'
    if sha(campaign) != campaign_sha256:
        raise ValueError('campaign differs from declared sealed bytes')
    runs = json.loads(campaign.read_text())['results']
    expected = {'M1-all-unmatched'} | {f'{model}-seed-{seed}'
                                     for model in ('M0', 'M2', 'M3', 'M4')
                                     for seed in (1337, 2027, 3407)}
    if len(runs) != 13 or {r['run_id'] for r in runs} != expected:
        raise ValueError('complete thirteen-run coverage required')
    results = []
    for run in runs:
        directory = base / run['run_id'] / 'full-native-audit'
        receipt = directory / 'episode-receipt.json'
        if sha(receipt) != run['receipt_sha256']:
            raise ValueError('receipt bytes differ')
        binding = json.loads(receipt.read_text())
        path = directory / 'observed-error-episodes.json'
        declared = binding['output_files'][path.name]
        if path.stat().st_size != declared['bytes'] or sha(path) != declared['sha256']:
            raise ValueError('episode bytes differ from sealed receipt')
        episodes = json.loads(path.read_text())['episodes']
        censored = 0
        reasons = collections.Counter()
        spans = []
        for e in episodes:
            if (e['last_timestamp_us'] - e['first_timestamp_us'] != e['observed_span_us']
                    or sum(e['observed_native_intervals_us']) != e['observed_span_us']
                    or len(e['event_links']) != e['observed_wrong_frames']):
                raise ValueError('episode time or frame arithmetic differs')
            if any(x['causal_effect_identified'] for x in e['event_links']):
                raise ValueError('unexpected causal claim in observable-only cohort')
            censored += int(e['right_censored'])
            reasons[e['end_reason']] += 1
            spans.append(e['observed_span_us'])
        if len(episodes) != binding['observed_error_episodes'] or censored != binding['censored_error_episodes']:
            raise ValueError('independent counts differ from receipt')
        results.append({'run_id': run['run_id'], 'episodes': len(episodes),
                        'right_censored': censored, 'right_censored_fraction': censored / len(episodes),
                        'end_reasons': dict(reasons), 'observed_span_total_us': sum(spans),
                        'maximum_observed_span_us': max(spans, default=0),
                        'strict_replay_pass': run['original_strict_replay_pass'],
                        'input_sha256': sha(path), 'receipt_sha256': sha(receipt),
                        'sealed_episode_byte_binding_verified': True})
    return {'auditor_sha256': sha(Path(__file__)), 'campaign_sha256': sha(campaign),
            'runs': results, 'scope': 'sealed observable error fragments and time arithmetic',
            'right_censored_records_not_treated_as_observed_endings': True,
            'complete_error_duration_distribution_accepted': False,
            'physical_source_identity_proven': False, 'full_E_acceptance': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True)
    p.add_argument('--campaign-sha256', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    result = audit(args.base, args.campaign_sha256)
    with Path(args.output).open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
