"""Pure extension assessment only. Never stops, starts, or changes a container.

Call with the complete ETA-only log for one admitted attempt, independently
bound by its supervisor. Transport logs cannot be substituted for this stream.
"""
import math


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def assess(records, *, now, max_log_age_seconds, allow_unknown_eta=False):
    if not finite(now) or not finite(max_log_age_seconds) or max_log_age_seconds <= 0:
        raise ValueError('finite time and explicit positive log freshness policy required')
    def result(allowed, reason):
        return {'extension_evidence_satisfied':allowed, 'reason':reason,
                'scientific_acceptance':False, 'runtime_action_taken':False}
    if not records:
        return result(False, 'missing_ETA_log')
    active = {}
    last_time = None
    required = {'stage','observed_at','completed','total','unit','elapsed_seconds',
                'seconds_since_actual_progress','recent_rate_per_second','rate_window_seconds',
                'eta_seconds','eta_unknown_reason','eta_scope','eta_method','outcome',
                'scientific_acceptance'}
    for row in records:
        if not isinstance(row, dict) or not required <= row.keys():
            return result(False, 'incomplete_ETA_record')
        stage, stamp = row['stage'], row['observed_at']
        if not isinstance(stage,str) or not stage or not finite(stamp):
            return result(False, 'invalid_stage_or_timestamp')
        if stamp > now or (last_time is not None and stamp < last_time):
            return result(False, 'future_or_regressed_timestamp')
        last_time = stamp
        count, total, elapsed = row['completed'],row['total'],row['elapsed_seconds']
        if not finite(count) or count < 0 or not finite(elapsed) or elapsed < 0:
            return result(False, 'invalid_work_counter')
        if total is not None and (not finite(total) or total < count or not row['unit']):
            return result(False, 'invalid_work_total')
        previous = active.get(stage)
        if previous is None:
            if count != 0 or row['outcome'] is not None:
                return result(False, 'missing_stage_begin')
        elif (count < previous['completed'] or elapsed < previous['elapsed_seconds'] or
              total != previous['total'] or row['unit'] != previous['unit']):
            return result(False, 'stage_counter_or_scope_changed')
        if row['scientific_acceptance'] is not False or not row['eta_scope'] or not row['eta_method']:
            return result(False, 'invalid_evidence_scope')
        rate, window, age, eta = (row[k] for k in ('recent_rate_per_second',
            'rate_window_seconds','seconds_since_actual_progress','eta_seconds'))
        if not finite(window) or window < 0 or any(
                x is not None and (not finite(x) or x < 0) for x in (rate,age,eta)):
            return result(False, 'invalid_rate_or_ETA')
        outcome = row['outcome']
        if outcome == 'failed':
            return result(False, 'stage_failed')
        if outcome not in (None,'completed'):
            return result(False, 'invalid_outcome')
        if outcome == 'completed':
            if total is not None and (count != total or eta != 0):
                return result(False, 'false_stage_completion')
            active.pop(stage, None)
        else:
            if eta is None:
                if not row['eta_unknown_reason']:
                    return result(False, 'unexplained_unknown_ETA')
            elif (total is None or rate is None or rate <= 0 or window <= 0 or
                  age is None or row['eta_unknown_reason'] is not None or
                  not math.isclose(eta,(total-count)/rate,rel_tol=1e-9,abs_tol=1e-6)):
                return result(False, 'ETA_calculation_not_supported')
            active[stage] = row
    if now-last_time > max_log_age_seconds:
        return result(False, 'stale_ETA_log')
    if not active:
        return result(False, 'no_active_stage_completion_requires_terminal_check')
    for row in active.values():
        if now-row['observed_at'] > max_log_age_seconds:
            return result(False, 'active_stage_log_stale')
        if row['eta_seconds'] is None:
            if not allow_unknown_eta:
                return result(False, 'active_stage_ETA_unknown_requires_review')
            # Explicit user decision: complete honest unknown-ETA records qualify.
            # Lack of progress is reported, never disguised as a numerical ETA.
            continue
        if row['seconds_since_actual_progress']+now-row['observed_at'] > max_log_age_seconds:
            return result(False, 'actual_progress_stale')
    return result(True, 'fresh_complete_ETA_log_unknown_allowed' if allow_unknown_eta else 'fresh_bounded_stage_ETA_supported')
