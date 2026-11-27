"""Step traces and aggregate progress for the two independent 16-process CI pools."""
from concurrent.futures import wait
import json
import os
from pathlib import Path
import time

from step_counters import Steps


def progress(kind, **fields):
    print('V2V_STEP '+json.dumps(dict(unit=int(os.environ['V2V_REPLAY_UNIT']),kind=kind,**fields),
                                 separators=(',',':')), flush=True)


class ReplaySteps(Steps):
    def __init__(self, path, *, attempt, rank=None):
        super().__init__(path.with_suffix('.jsonl.gz'), attempt=attempt, rank=rank)
        self.folder = path.parent
        self.last_update = 0.
        self.phase_totals = {}

    def emit(self, kind, **fields):
        super().emit(kind, **fields)
        if kind == 'history_start':
            return
        if kind.endswith('_phase_start'):
            self.phase_totals = fields.copy()
        if self.rank is not None and kind in ('component_start','ci_step_complete','history_complete'):
            self.component = fields.get('component', self.history.get('component', getattr(self,'component',None)))
        now = time.monotonic()
        first = kind == 'ci_step_complete' and self.ci_steps == 1
        force = first or kind.endswith(('_start','_failed','_complete')) and kind in (
            'rank_start','rank_failed','rank_complete','review_start','review_failed','review_complete')
        interval = 5 if self.rank is not None else 30
        if now-self.last_update < interval and not (force or kind.endswith('_phase_start')):
            return
        self.last_update = now
        if self.rank is None:
            if kind != 'component_reconciled':
                data = dict(self.phase_totals, events=self.events)
                data.update(fields)
                data.pop('unit',None)
                progress(kind,**data)
            return
        data = dict(rank=self.rank,pid=os.getpid(),component=getattr(self,'component',None),
                    ci_steps=self.ci_steps,histories=self.histories,kind=kind)
        snapshot = self.folder/f'live-{self.rank}.json'
        tmp = snapshot.with_suffix('.tmp')
        tmp.write_text(json.dumps(data))
        os.replace(tmp,snapshot)


def collect_reports(futures, census, folder):
    total = census['totals']['late_history_steps']-census['totals']['late_histories']
    previous_count = -1
    last_print = 0.
    while True:
        _, pending = wait(futures,timeout=5)
        for f in futures:
            if f.done() and f.exception() is not None:
                f.result()
        rows = [json.loads(p.read_bytes()) for p in sorted(folder.glob('live-*.json'))]
        pids = {r['pid'] for r in rows}
        assert len(pids) == len({r['rank'] for r in rows}) == len(rows)
        count = sum(r['ci_steps'] > 0 for r in rows)
        if count != previous_count or not pending or time.monotonic()-last_print >= 30:
            progress('parallel_replay', processes_with_steps=count, workers=len(futures),
                     ci_steps=sum(r['ci_steps'] for r in rows),total_ci_steps=total,
                     histories=sum(r['histories'] for r in rows), total_histories=census['totals']['late_histories'],
                     ranks=rows)
            previous_count,last_print=count,time.monotonic()
        if not pending:
            assert count == len(futures)
            return [f.result() for f in futures]


def cpu_limits():
    cgroup=Path('/sys/fs/cgroup')
    cpu_max=cgroup/'cpu.max'
    if cpu_max.exists():
        quota,period=cpu_max.read_text().split()
    else:
        for cpu in (cgroup/'cpu', cgroup/'cpu,cpuacct', cgroup):
            if (cpu/'cpu.cfs_quota_us').exists():
                quota=(cpu/'cpu.cfs_quota_us').read_text().strip()
                period=(cpu/'cpu.cfs_period_us').read_text().strip()
                break
        else:
            return dict(cpu_affinity=len(os.sched_getaffinity(0)), cgroup_cpu_quota='unknown')
    return dict(cpu_affinity=len(os.sched_getaffinity(0)),
                cgroup_cpu_quota='unlimited' if quota in ('-1','max') else int(quota)/int(period))
