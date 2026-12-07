"""Complete unknown-total ETA records; heartbeats never increment actual work."""
import math,threading,time
from storage_stage_eta_candidate import StageETA
from durable_eta_log_candidate import DurableETALog

class RankETAObserver:
    def __init__(self,path,*,attempt_id,max_bytes,interval_seconds=30):
        if not math.isfinite(interval_seconds) or interval_seconds<=0:raise ValueError('positive interval required')
        self.log=DurableETALog(path,attempt_id=attempt_id,max_bytes=max_bytes)
        self.interval=interval_seconds;self.lock=threading.Lock();self.active={};self.error=None;self.closed=False
        self.stop=threading.Event();self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start()

    def __call__(self,event):
        with self.lock:
            if self.error is not None:raise RuntimeError('ETA writer failed') from self.error
            if self.closed:raise RuntimeError('ETA observer closed')
            name=event['stage'];count=event['completed'];unit=event['unit'];outcome=event.get('outcome')
            first=name not in self.active
            if first:
                if count!=0 or outcome is not None:raise ValueError('missing phase begin')
                self.active[name]=StageETA(name,total=None,unit=unit)
            stage=self.active[name]
            if stage.unit!=unit:raise ValueError('phase unit changed')
            row=stage.report(count,outcome=outcome)
            # Actual counters update on every callback; durable records are periodic
            # plus mandatory begin/end. No work-count increment on timer callbacks.
            if first or outcome is not None:self.log.emit(row)
            if outcome is not None:del self.active[name]

    def heartbeat(self):
        with self.lock:
            if self.error is not None:raise RuntimeError('ETA writer failed') from self.error
            for stage in self.active.values():self.log.emit(stage.report())

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:self.heartbeat()
            except BaseException as error:
                with self.lock:self.error=error
                return

    def close(self,*,failed=False):
        self.stop.set();self.thread.join()
        with self.lock:
            try:
                if self.error is not None:raise RuntimeError('ETA writer failed') from self.error
                if self.active and not failed:raise RuntimeError('cannot close successful observer with unfinished phases')
                for stage in self.active.values():self.log.emit(stage.report(outcome='failed'))
                self.active.clear()
            finally:self.closed=True;self.log.close()
