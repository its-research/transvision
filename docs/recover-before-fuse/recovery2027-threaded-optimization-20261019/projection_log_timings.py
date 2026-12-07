"""Extract only complete, verified same-event timing pairs from bounded logs."""
import math


def paired_timings(rows):
    ends = {}
    verified = set()
    conflicts = set()
    for row in rows:
        if row.get('observation', '').startswith('process heartbeat'):
            continue
        key = (row.get('event_index'), row.get('event_id'))
        if not isinstance(key[0], int) or not isinstance(key[1], str):
            continue
        if row.get('stage') == 'paired_event_verified':
            if row.get('completed_events') == key[0] + 1:
                verified.add(key)
        if row.get('stage') != 'event_end':
            continue
        arm, seconds = row.get('arm'), row.get('event_seconds')
        if arm not in ('baseline', 'threaded'):
            continue
        if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            continue
        values = ends.setdefault(key, {})
        if arm in values and values[arm] != seconds:
            conflicts.add(key)
        values[arm] = seconds
    result = []
    for key in sorted(verified - conflicts):
        values = ends.get(key, {})
        if set(values) != {'baseline', 'threaded'}:
            continue
        result.append({'event_index': key[0], 'event_id': key[1],
                       'baseline_seconds': values['baseline'],
                       'projection_seconds': values['threaded'],
                       'observed_ratio': values['baseline'] / values['threaded']})
    return result
