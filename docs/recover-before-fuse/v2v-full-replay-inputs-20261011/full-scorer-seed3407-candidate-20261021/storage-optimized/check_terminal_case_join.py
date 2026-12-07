"""Adversarial collector controls, using the sealed real schedule identities.

Synthetic score hashes/counts exercise cross-report joins only; these controls
are not a numerical acceptance or an experiment result.
"""
import copy
import hashlib
import json
from pathlib import Path

from collect_complete_scorer import verify_case_byte_join
from verify_complete_cache_CUDA import expected_events

HERE = Path(__file__).resolve().parent


def main():
    package = json.loads((HERE.parents[1] / 'A100-complete-scorer-storage-payload-seed3407-20261021.json').read_text())
    plan_path = Path(package['plan'])
    raw = plan_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == package['plan_sha256']
    plan = json.loads(raw)
    expected = expected_events(plan)
    members, archived, cases, pins = {}, {}, [], {}
    for rank in range(4):
        assigned = sorted(plan['sequences'])[rank::4]
        receipt = dict(completed=True, rank=rank, seed=3407, split='official_test',
                       checkpoint_sha256=plan['checkpoint_sha256'],
                       branch_state_executed=False, full_cohort_forward_accepted=False,
                       TF32_matmul=False, TF32_cudnn=False, native_architectures=['sm_80'],
                       GPU_uuid=plan['expected_GPU_UUIDs'][rank], assigned_sequences=assigned, cases=[])
        for sid in assigned:
            for delay in (0, 100000, 200000):
                case = dict(sequence_id=sid, delay_us=delay, rows=1, events=[
                    dict(event_id=e, decision_us=t, new_rows=int(i == 0))
                    for i, (e, t) in enumerate(expected[(sid, delay)])])
                report = dict(rank=rank, sequence_id=sid, delay_us=delay, rows=1)
                for kind in ('inputs', 'scores'):
                    name = f'{sid}-{delay}-{kind}'
                    pin = hashlib.sha256(name.encode()).hexdigest()
                    case[kind] = dict(path=name, sha256=pin)
                    report[kind + '_sha256'] = pin
                    member = f'rank-{rank}/{name}'
                    members[member] = dict(sha256=pin)
                    pins['/synthetic/' + member] = pin
                receipt['cases'].append(case)
                cases.append(report)
        name = f'rank-{rank}/receipt.json'
        archived[name] = receipt
        pin = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
        members[name] = dict(sha256=pin)
        pins['/synthetic/' + name] = pin
    numeric = dict(seed=3407, split='official_test', scientific_acceptance=False,
                   raw_feature_or_parent_support_independent_acceptance=False,
                   branch_state_accepted=False, full_cohort_forward_accepted=False,
                   max_absolute_logit_error=0., max_absolute_log_probability_error=0.,
                   cases=cases, rows=27, input_sha256=pins)
    baseline = (numeric, archived, members)
    result = verify_case_byte_join(plan, *baseline, expected)
    checks = ['complete_real_schedule_synthetic_join_passes']

    def reject(name, mutate):
        n, a, m = copy.deepcopy(baseline)
        mutate(n, a, m)
        try:
            verify_case_byte_join(plan, n, a, m, expected)
        except (AssertionError, KeyError):
            checks.append(name)
        else:
            raise AssertionError('Invalid evidence accepted: ' + name)

    reject('wrong_numeric_seed', lambda n,a,m: n.update(seed=2027))
    reject('wrong_receipt_seed', lambda n,a,m: a['rank-0/receipt.json'].update(seed=2027))
    reject('omitted_numeric_case', lambda n,a,m: n['cases'].pop())
    reject('duplicate_numeric_case', lambda n,a,m: n['cases'].__setitem__(1, copy.deepcopy(n['cases'][0])))
    reject('wrong_case_identity', lambda n,a,m: n['cases'][0].update(sequence_id='unregistered'))
    reject('wrong_rank', lambda n,a,m: n['cases'][0].update(rank=3))
    reject('wrong_case_rows', lambda n,a,m: n['cases'][0].update(rows=2))
    reject('wrong_numeric_score_hash', lambda n,a,m: n['cases'][0].update(scores_sha256='0'*64))
    reject('missing_input_pin', lambda n,a,m: n['input_sha256'].pop(next(iter(n['input_sha256']))))
    reject('extra_input_pin', lambda n,a,m: n['input_sha256'].update({'/synthetic/rank-0/extra':'0'*64}))
    reject('duplicate_normalized_pin', lambda n,a,m: n['input_sha256'].update({next(iter(n['input_sha256'])).replace('/synthetic/', '/other/'):next(iter(n['input_sha256'].values()))}))
    reject('wrong_archive_hash', lambda n,a,m: m[next(iter(m))].update(sha256='0'*64))
    reject('wrong_checkpoint', lambda n,a,m: a['rank-0/receipt.json'].update(checkpoint_sha256='0'*64))
    reject('duplicate_GPU', lambda n,a,m: a['rank-1/receipt.json'].update(GPU_uuid=a['rank-0/receipt.json']['GPU_uuid']))
    reject('missing_event', lambda n,a,m: a['rank-0/receipt.json']['cases'][0]['events'].pop())
    reject('wrong_event_row_sum', lambda n,a,m: a['rank-0/receipt.json']['cases'][0]['events'][0].update(new_rows=2))
    reject('unsafe_archive_path', lambda n,a,m: a['rank-0/receipt.json']['cases'][0]['inputs'].update(path='../inputs'))
    reject('nan_numeric_maximum', lambda n,a,m: n.update(max_absolute_logit_error=float('nan')))
    reject('infinite_numeric_maximum', lambda n,a,m: n.update(max_absolute_log_probability_error=float('inf')))
    reject('unsupported_scientific_claim', lambda n,a,m: n.update(scientific_acceptance=True))
    out = dict(checks=checks, checks_passed=len(checks), fixture='synthetic rows on sealed real 5979 event identities',
               positive_join=result, scientific_acceptance=False, remote_task_modified=False,
               collector_sha256=hashlib.sha256((HERE/'collect_complete_scorer.py').read_bytes()).hexdigest(),
               controls_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               plan_sha256=hashlib.sha256(raw).hexdigest())
    (HERE/'terminal-case-join-controls-20261021.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
