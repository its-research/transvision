"""Periodic observability while work blocks; no retries or resource decisions."""
import threading
import math
from storage_stage_eta_candidate import StageETA


class PeriodicStage:
    def __init__(self, stage, emit, *, interval=30, **kwargs):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError('positive finite reporting interval required')
        self.eta = StageETA(stage, **kwargs)
        self.emit, self.interval = emit, interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.closed = False
        self.last_emit = self.eta.clock()

    def __enter__(self):
        if self.thread is not None or self.closed:
            raise ValueError('stage cannot be reused')
        self.emit(self.eta.report())
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name='storage-eta-observer')
        self.thread.start()
        return self

    def _run(self):
        try:
            while not self.stop.wait(self.interval):
                with self.lock:
                    report = self.eta.report()
                    report['periodic_observation'] = True
                    self.emit(report)
                    self.last_emit = self.eta.clock()
        except BaseException as error:
            self.error = error
            self.stop.set()

    def advance(self, completed):
        with self.lock:
            if self.closed or self.stop.is_set():
                raise RuntimeError('ETA reporting is unavailable') from self.error
            report = self.eta.report(completed)
            now = self.eta.clock()
            if now-self.last_emit >= self.interval:
                self.emit(report)
                self.last_emit = now

    def __exit__(self, kind, value, traceback):
        self.stop.set()
        self.thread.join(timeout=2)
        self.closed = True
        if self.thread.is_alive():
            raise RuntimeError('ETA reporter did not terminate; deployment unqualified')
        if self.error is not None:
            raise RuntimeError('ETA reporting failed') from self.error
        with self.lock:
            self.emit(self.eta.report(outcome='failed' if kind else 'completed'))
        return False
