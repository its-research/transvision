"""Linux synthetic protocol check. Run with the generated directory first on sys.path."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

from event_candidate_timing import EventTiming, measure_candidate
from ordered_teacher_candidate_pool import NUMERIC_SHA, OrderedSelection


class TimingChecks(unittest.TestCase):
    def test_result_and_witness_accounting(self):
        def verify(record, context, config, witness):
            return [witness(key) for key in record]

        result, row = measure_candidate(verify, ["a", "b"], {}, {}, str.upper)
        self.assertEqual(result, ["A", "B"])
        self.assertEqual(row["witness"]["calls"], 2)
        for unit in ("wall_ns", "thread_cpu_ns"):
            self.assertEqual(row["verify_" + unit], row["recompute_" + unit] + row["witness"][unit])
            self.assertGreaterEqual(row["recompute_" + unit], 0)
        with self.assertRaises(KeyError):
            measure_candidate(verify, ["a"], {}, {}, {}.__getitem__)

    def test_event_filter_ordered_wait_and_parent_reads(self):
        class Immediate:
            def submit(self, function, job):
                idx, record, ctx, cfg, digest, timed = job
                row = dict(index=idx, input_sha256=digest, numeric_source_sha256=NUMERIC_SHA,
                           witness_refs=["a", "b"], result=idx)
                return SimpleNamespace(result=lambda: (row, {"worker_pid": 123} if timed else None))

        records = [dict(component=i, probe_witness=dict(before_sha256="a", after_sha256="b"))
                   for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timing.jsonl"
            with EventTiming("0016", 8, path) as timer:
                owner = SimpleNamespace(event_timer=timer, active=None, poisoned=False, worker_refs=set(),
                                        executor=Immediate(), submission_window=2)
                for ordinal in (7, 8, 9):
                    with OrderedSelection(owner, records, {}, {}, ordinal) as selection:
                        for i, record in enumerate(records):
                            self.assertEqual(selection.parent_witness(str.upper, "a"), "A")
                            self.assertEqual(selection.result(record), i)
                            self.assertEqual(selection.parent_witness(str.upper, "b"), "B")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            candidates = [r for r in rows if r["kind"] == "candidate"]
            self.assertEqual([r["index"] for r in candidates], [0, 1, 2])
            self.assertEqual([r["parent_ordered_wait"]["calls"] for r in candidates], [1, 1, 1])
            self.assertEqual(rows[-2]["parent_witness"]["calls"], 6)
            self.assertEqual(rows[-1]["selections"], 1)


if __name__ == "__main__":
    if sys.platform != "linux":
        raise SystemExit("Linux test only")
    unittest.main()
