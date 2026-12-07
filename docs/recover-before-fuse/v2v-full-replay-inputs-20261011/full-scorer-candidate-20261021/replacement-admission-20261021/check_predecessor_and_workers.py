"""Read-only prerequisite assessment. This module cannot create/enqueue tasks."""
import datetime

PREDECESSOR = 'dd343428c89e4f80acf68b3c501043ff'
WORKER = '10.100.34.18-A100:gpu4,5,6,7'
PREFIX = '10.100.34.18-A100:gpu'


def assess(predecessor, terminal_receipt, workers, existing_attempts, now):
    reasons = []
    if predecessor.get('id') != PREDECESSOR or predecessor.get('status') != 'completed':
        reasons.append('exact predecessor is not completed')
    receipt = terminal_receipt or {}
    if not (receipt.get('task_id') == PREDECESSOR
            and receipt.get('status') == 'completed'
            and receipt.get('full_registered_bytes_read_back') is True
            and receipt.get('all46_factor_and_five_oracle_report_coverage_readback') is True):
        reasons.append('complete predecessor terminal readback is missing')
    if existing_attempts:
        reasons.append('existing attempt must be inspected; do not duplicate or retry')
    observed = []
    ids = set()
    for row in workers:
        name = row.get('id', '')
        if not name.startswith(PREFIX):
            continue
        if name in ids:
            reasons.append('duplicate worker identity')
        ids.add(name)
        try:
            tokens = name[len(PREFIX):].split(',')
            cards = {int(n) for n in tokens}
            if len(cards) != len(tokens) or not cards <= set(range(8)):
                raise ValueError('invalid GPU indexes')
        except ValueError:
            reasons.append('unparseable worker physical intersection')
            continue
        if not cards & {4, 5, 6, 7}:
            continue
        observed.append(name)
        if row.get('task'):
            reasons.append('physical intersection occupied: ' + name)
        try:
            timestamp = datetime.datetime.fromisoformat(row['last_activity_time'])
            age = (now - timestamp).total_seconds()
            if not 0 <= age < 90:
                raise ValueError('stale or future worker snapshot')
        except (KeyError, TypeError, ValueError):
            reasons.append('worker freshness unverified: ' + name)
    # Both registered worker views must be visible; an absent eight-card view
    # cannot be interpreted as free hardware.
    if WORKER not in observed or PREFIX + '0,1,2,3,4,5,6,7' not in observed:
        reasons.append('required four/eight-card worker views missing')
    return dict(predecessor_and_worker_prerequisites_passed=not reasons,
                reasons=reasons, overlapping_worker_views=observed,
                complete_workload_resource_admitted=False, ready_to_submit=False,
                remaining=['fresh physical UUID/process binding and complete workload CPU/RAM/disk admission',
                           'bind byte-verified payload, environment, and applicable execution authority',
                           'repeat live overlap/deduplication checks immediately before submission'],
                task_created=False, scientific_acceptance=False)
