"""Observability only: bounded recent-rate ETA, never acceptance or a watchdog."""
from collections import deque
import math
import time


class StageETA:
    def __init__(self, stage, *, total=None, unit=None, window_seconds=120,
                 clock=time.monotonic, wall_clock=time.time):
        if not stage or (total is not None and
                         (not math.isfinite(total) or total < 0 or not unit)):
            raise ValueError('stage and valid bounded workload required')
        if window_seconds <= 0 or not math.isfinite(window_seconds):
            raise ValueError('positive finite rate window required')
        self.stage, self.total, self.unit = stage, total, unit
        self.clock, self.wall_clock, self.window = clock, wall_clock, window_seconds
        self.started = self.previous_time = clock()
        self.completed = 0
        self.last_progress = None
        self.samples = deque([(self.started, 0)], maxlen=1024)
        self.terminal = None

    def report(self, completed=None, *, outcome=None):
        if self.terminal is not None:
            raise ValueError('terminal stage cannot resume')
        now = self.clock()
        if now < self.previous_time:
            raise ValueError('monotonic clock regressed')
        if outcome not in (None, 'completed', 'failed'):
            raise ValueError('invalid terminal outcome')
        value = self.completed if completed is None else completed
        if (not math.isfinite(value) or value < self.completed or
                (self.total is not None and value > self.total)):
            raise ValueError('work counter must be finite, monotonic and bounded')
        if outcome == 'completed' and self.total is not None and value != self.total:
            raise ValueError('incomplete workload cannot be reported completed')
        if value > self.completed:
            self.last_progress = now
        self.completed, self.previous_time = value, now
        if now == self.samples[-1][0]:
            self.samples[-1] = (now, value)
        else:
            self.samples.append((now, value))
        while len(self.samples) > 1 and self.samples[0][0] < now-self.window:
            self.samples.popleft()
        start, count = self.samples[0]
        rate = (value-count)/(now-start) if now > start else None
        reason, eta = 'insufficient_recent_progress', None
        if self.total is None:
            reason = 'work_total_unknown'
        elif outcome == 'failed':
            reason = 'stage_failed'
        elif outcome == 'completed':
            reason, eta = None, 0
        elif rate is not None and rate > 0:
            reason, eta = None, (self.total-value)/rate
        self.terminal = outcome
        return dict(stage=self.stage, observed_at=self.wall_clock(),
                    completed=value, total=self.total, unit=self.unit,
                    elapsed_seconds=now-self.started,
                    seconds_since_actual_progress=(None if self.last_progress is None
                                                   else now-self.last_progress),
                    recent_rate_per_second=rate, rate_window_seconds=now-start,
                    eta_seconds=eta, eta_unknown_reason=reason,
                    eta_scope='this stage only; excludes subsequent stages and acceptance',
                    eta_method='remaining bounded work / recent observed rate',
                    outcome=outcome, scientific_acceptance=False)
