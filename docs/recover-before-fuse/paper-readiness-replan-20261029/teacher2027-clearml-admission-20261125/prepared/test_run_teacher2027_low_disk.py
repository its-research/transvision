"""Local synthetic lifecycle controls; no real teacher inputs or ClearML calls."""

import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ENTRY = Path(__file__).with_name("run_teacher2027_low_disk.py")
spec = importlib.util.spec_from_file_location("low_disk_runner_under_test", ENTRY)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def capacity(evidence=1024 * 1024, scratch=1024 * 1024):
    return {"payload_bytes_by_sequence": {"0000": 1024 * 1024},
            "reserve_budget": {"logs_and_final_evidence": evidence, "scratch": scratch}}


class RunnerControls(unittest.TestCase):
    def test_recovered_sources_remain_exact(self):
        for name, digest in runner.SOURCE_PINS.items():
            self.assertEqual(runner.sha(runner.RECOVERED / name), digest, name)

    def test_missing_adapter_blocks_before_context_or_process(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(output=Path(root) / "not-created")
            with patch.object(runner, "check_runtime_gates", return_value=({}, {})), \
                    patch.object(runner, "load_context", side_effect=AssertionError("must not read numerical inputs")), \
                    patch.object(runner.subprocess, "Popen", side_effect=AssertionError("must not launch")):
                with self.assertRaisesRegex(RuntimeError, "integration is pending"):
                    runner.supervisor(args, [])
            self.assertFalse(args.output.exists())

    def test_boolean_json_is_not_collector_adapter(self):
        with self.assertRaisesRegex(RuntimeError, "adapter is incomplete"):
            runner.require_collector_adapter({"ready": True, "verified": True}, SimpleNamespace())

    def test_single_completed_reader_cannot_be_reused_for_sequences(self):
        args = SimpleNamespace(task_id="f" * 32, collector_task_id="e" * 32, reader_entry_sha256="d" * 64)
        adapter = SimpleNamespace(reader_identity=lambda sid: {"task_id": "1" * 32, "entry_sha256": "d" * 64})
        with self.assertRaisesRegex(RuntimeError, "own completed reader"):
            runner.reader_map(adapter, ["0000", "0001"], args, {})

    def test_distinct_readers_require_external_mapping_hash(self):
        args = SimpleNamespace(task_id="f" * 32, collector_task_id="e" * 32, reader_entry_sha256="d" * 64)
        mapping = {"0000": {"task_id": "1" * 32, "entry_sha256": "d" * 64},
                   "0001": {"task_id": "2" * 32, "entry_sha256": "d" * 64}}
        adapter = SimpleNamespace(reader_identity=lambda sid: mapping[sid])
        isolation = {"external_reader_mapping_sha256": hashlib.sha256(runner.canonical(mapping)).hexdigest()}
        self.assertEqual(runner.reader_map(adapter, mapping, args, isolation), mapping)
        with self.assertRaisesRegex(RuntimeError, "not externally pinned"):
            runner.reader_map(adapter, mapping, args, {})

    def test_real_child_zero_exit_is_observed(self):
        with tempfile.TemporaryDirectory() as root:
            child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(0)"], start_new_session=True)
            try:
                self.assertEqual(runner.wait_child(child, Path(root), capacity()), 0)
                self.assertEqual(child.returncode, 0)
            finally:
                runner.stop_child(child)

    def test_real_child_failure_exit_is_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(17)"], start_new_session=True)
            try:
                self.assertEqual(runner.wait_child(child, Path(root), capacity()), 17)
                self.assertEqual(child.returncode, 17)
            finally:
                runner.stop_child(child)

    def test_large_derived_payload_not_charged_as_small_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            sequence = output / "0000"
            sequence.mkdir()
            (sequence / "sequence-00.sqlite").write_bytes(b"x" * (1024 * 1024))
            (sequence / "audit.jsonl").write_bytes(b"audit\n")
            (sequence / "predictions.jsonl").write_bytes(b"prediction\n")
            result = runner.budget_snapshot(output, capacity(evidence=1, scratch=1))
            self.assertEqual(result["evidence_allocated_bytes"], 0)

    def test_logs_over_budget_stop_and_preserve_child_output(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            log = output / "numeric.stdout"
            with log.open("wb") as stream:
                child = subprocess.Popen([sys.executable, "-c",
                    "import os,time; os.write(1,b'x'*65536); time.sleep(30)"],
                    stdout=stream, start_new_session=True)
                try:
                    with self.assertRaisesRegex(RuntimeError, "log/evidence budget exceeded"):
                        runner.wait_child(child, output, capacity(evidence=4096))
                finally:
                    runner.stop_child(child)
            self.assertIsNotNone(child.returncode)
            self.assertNotEqual(child.returncode, 0)
            self.assertGreater(log.stat().st_size, 4096)

    def test_scratch_over_budget_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            (output / "scratch").mkdir()
            (output / "scratch" / "temp").write_bytes(b"x" * 8192)
            with self.assertRaisesRegex(RuntimeError, "scratch budget exceeded"):
                runner.budget_snapshot(output, capacity(scratch=4096))

    def test_ack_timeout_does_not_remove_anything(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            payload = path / "retained-payload"
            payload.write_bytes(b"keep")
            args = SimpleNamespace(ack_dir=path, ack_timeout_seconds=0.01, ack_poll_seconds=0.005)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(TimeoutError, "retain payload"):
                    runner.wait_for_ack(args, "0000")
            self.assertEqual(payload.read_bytes(), b"keep")

    def test_ack_symlink_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "untrusted").write_text("{}")
            (path / "0000.json").symlink_to(path / "untrusted")
            args = SimpleNamespace(ack_dir=path, ack_timeout_seconds=0.01, ack_poll_seconds=0.005)
            with self.assertRaisesRegex(RuntimeError, "unsafe reader acknowledgement"):
                runner.wait_for_ack(args, "0000")

    def test_write_once_preserves_prior_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "exit.json"
            runner.write_once(path, {"returncode": 139})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                runner.write_once(path, {"returncode": 0})
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
