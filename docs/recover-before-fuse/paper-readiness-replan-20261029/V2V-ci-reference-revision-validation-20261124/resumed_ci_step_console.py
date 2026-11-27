"""Runtime entry point bundled with the registered step hooks and counters."""
import gzip
import json
from pathlib import Path
import sys
import time


class LiveSteps(Steps):
    def __init__(self, path, unit, attempt):
        super().__init__(path, attempt=attempt)
        self.unit = unit
        self.last_print = 0.0
        self.phase_totals = {}

    def emit(self, kind, **fields):
        super().emit(kind, **fields)
        if kind == 'history_start':
            return
        phase_start = kind.endswith('_phase_start')
        if phase_start:
            self.phase_totals = fields.copy()
        elif kind == 'census_component_start':
            self.phase_totals['total_components'] = fields['total_components']
        now = time.monotonic()
        first_step = ((kind == 'event_complete' and self.events == 1) or
                      (kind == 'ci_step_complete' and self.ci_steps == 1))
        if not (phase_start or first_step or now - self.last_print >= 30 or
                kind in ('review_start', 'review_complete', 'review_failed')):
            return
        self.last_print = now
        status = dict(self.phase_totals)
        status.update(fields)
        status.update(unit=self.unit, kind=kind, events=self.events, histories=self.histories,
                      ci_steps=self.ci_steps, components_complete=self.components)
        if self.history:
            status.update(self.history)
        print('V2V_STEP '+json.dumps(status, separators=(',', ':')), flush=True)


def main():
    import resumed_ci_case as resumed
    import direct_ci_case as direct
    import scan_ci_state_charges as charges
    import verify_late_ci_histories as late

    unit, attempt = int(sys.argv[1]), sys.argv[2]
    assert unit in (62, 80)
    sys.argv = sys.argv[3:]
    case = Path(sys.argv[0]).resolve(strict=True)
    assert Path(resumed.__file__).resolve() == case
    output = Path(sys.argv[sys.argv.index('--output')+1])
    progress = LiveSteps(output.parent/f'unit{unit}-steps.jsonl.gz', unit, attempt)
    try:
        install(resumed, direct, charges, late, progress.emit)
        progress.emit('review_start', case=case.name)
        resumed.main()
        report = json.loads(output.read_bytes())
        assert report['unit'] == unit
        progress.finish(report)
    except BaseException as exc:
        progress.emit('review_failed', error=type(exc).__name__)
        raise
    finally:
        progress.close()


if __name__ == '__main__':
    main()
