"""Linux candidate: four independently collected slots, never retry a sequence.

Callbacks are supplied by the source-bound, isolated production launcher. This
module alone does not confer numerical admission or publish a ClearML task.
"""
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


class Slots:
    def __init__(self, requested, accepted=(), active=()):
        requested = list(requested)
        if (not requested or len(set(requested)) != len(requested)
                or any(not isinstance(s, str) or not re.fullmatch(r"[0-9]{4}", s) for s in requested)):
            raise ValueError("distinct original sequence IDs required")
        accepted, active = set(accepted), set(active)
        if accepted & active:
            raise ValueError("contradictory accepted/active source inventory")
        self.excluded = set(requested) & (accepted | active)
        self.pending = deque(s for s in requested if s not in self.excluded)
        self.running = set()
        self.collecting = set()
        self.accepted = set()
        self.failed = set()
        self.halted = False

    def take(self):
        if self.halted or not self.pending or len(self.running | self.collecting) >= 4:
            return None
        sid = self.pending.popleft()
        self.running.add(sid)
        return sid

    def exited(self, sid, code):
        if sid not in self.running or type(code) is not int:
            raise ValueError("unowned or duplicate process exit")
        self.running.remove(sid)
        if code:
            self.failed.add(sid)
            self.halted = True
        else:
            self.collecting.add(sid)

    def collected(self, sid, passed):
        if sid not in self.collecting or type(passed) is not bool:
            raise ValueError("collector must bind a successful owned exit")
        self.collecting.remove(sid)
        if passed:
            self.accepted.add(sid)
        else:
            self.failed.add(sid)
            self.halted = True


def run_dynamic(requested, output, *, accepted, active, admit_launch,
                command_for, collect_and_verify, observe, interval=20):
    """Refill only after external full source/report SHA verification succeeds.

admit_launch(sid, live_ids) must revalidate exclusivity, physical GPU bindings,
CPU quota, all-parent/child memory and retained-output capacity before each
launch. command_for retains the frozen sandbox. collect_and_verify returns a
source-bound ACK; no slot is released for a step count or exit zero alone.
No callback here may stop a task. Every started child drains on any failure.
"""
    if sys.platform != "linux" or not __debug__ or interval <= 0:
        raise RuntimeError("Linux assertions and positive sampling interval required")
    slots = Slots(requested, accepted, active)
    output = Path(output)
    output.mkdir(mode=0o700)
    children, ended, errors = {}, {}, []
    with (output / "steps.jsonl").open("x") as log:
        def emit(phase, **values):
            row = dict(at=datetime.now(timezone.utc).isoformat(), phase=phase,
                       automatic_retry=False, **values)
            text = json.dumps(row, allow_nan=False)
            log.write(text + "\n")
            log.flush()
            os.fsync(log.fileno())
            print(text, flush=True)

        emit("inventory", requested=list(requested), excluded=sorted(slots.excluded))
        next_sample = time.monotonic()
        try:
            while slots.pending or children:
                # Inspect ALL exits before refilling: a peer failure forbids new work.
                for sid, child in list(children.items()):
                    if child.poll() is None:
                        continue
                    code = child.wait()
                    slots.exited(sid, code)
                    ended[sid] = code
                    del children[sid]
                    emit("process_exited", sequence_id=sid, exit_code=code)
                for sid in sorted(slots.collecting):
                    try:
                        ack = collect_and_verify(sid, output / sid)
                        if not isinstance(ack, dict) or ack.get("sequence_id") != sid or ack.get("complete_source_report_readback") is not True:
                            raise ValueError("missing complete independent source/report ACK")
                        slots.collected(sid, True)
                        emit("sequence_collected", sequence_id=sid, ack=ack)
                    except Exception as exc:
                        slots.collected(sid, False)
                        errors.append(dict(sequence_id=sid, error_type=type(exc).__name__, error=str(exc)))
                        emit("collection_failed", **errors[-1])
                # A child may have failed while another report was being collected.
                if any(p.poll() is not None for p in children.values()):
                    continue
                while not slots.halted and len(children) < 4 and slots.pending:
                    sid = slots.pending[0]
                    admission = admit_launch(sid, tuple(children))
                    if not isinstance(admission, dict) or admission.get("sequence_id") != sid:
                        raise ValueError("launch admission must identify exact sequence")
                    if any(p.poll() is not None for p in children.values()):
                        break
                    assert slots.take() == sid
                    root = output / sid
                    root.mkdir(mode=0o700)
                    argv, env = command_for(sid, root)
                    with (root / "stdout.log").open("xb") as out, (root / "stderr.log").open("xb") as err:
                        start = datetime.now(timezone.utc).isoformat()
                        child = subprocess.Popen(argv, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                                 stdout=out, stderr=err, start_new_session=True)
                    children[sid] = child
                    emit("process_started", sequence_id=sid, pid=child.pid, started=start,
                         admission=admission, candidate_workers=2)
                if slots.halted and not children:
                    break
                if time.monotonic() >= next_sample:
                    emit("progress", sequences=[observe(s, p, output / s) for s, p in children.items()],
                         collected=sorted(slots.accepted), pending=list(slots.pending))
                    next_sample = time.monotonic() + interval
                if children:
                    time.sleep(min(interval, 0.25))
        except Exception as exc:
            slots.halted = True
            errors.append(dict(error_type=type(exc).__name__, error=str(exc)))
            emit("supervisor_failed", **errors[-1])
            raise
        finally:
            # Do not stop, restart, or replace any started process on failure.
            for sid, child in children.items():
                ended[sid] = child.wait()
                emit("drained_after_failure", sequence_id=sid, exit_code=ended[sid])
            emit("terminal", exits=ended, collected=sorted(slots.accepted), failed=sorted(slots.failed),
                 pending=list(slots.pending), errors=errors,
                 succeeded=not slots.halted and not slots.pending and not slots.running and not slots.collecting)
    if slots.halted:
        raise RuntimeError("failed attempt retained; no automatic retry or refill")
    return sorted(slots.accepted)
