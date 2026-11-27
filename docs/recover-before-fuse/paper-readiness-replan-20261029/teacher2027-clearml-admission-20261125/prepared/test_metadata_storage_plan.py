"""Synthetic metadata wiring only; never imports or runs scientific oracles."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest

import admit_teacher2027_metadata_once as gate
import low_disk_storage as storage


class MetadataPlanIntegration(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        self.args = SimpleNamespace(
            reserve_bytes=1024**3,
            storage_module_sha256=hashlib.sha256((root / "low_disk_storage.py").read_bytes()).hexdigest(),
            low_disk_runner=root / "run_teacher2027_low_disk.py",
            low_disk_runner_sha256=hashlib.sha256((root / "run_teacher2027_low_disk.py").read_bytes()).hexdigest())
        self.coverage = {sid: {name: {"bytes": 0, "sha256": "1" * 64}
                              for name in storage.ORIGINAL_NAMES} for sid in storage.SEQUENCES}
        # Only integer sizes. No corresponding experiment data are created.
        self.coverage["0000"]["sequence-0.sqlite"]["bytes"] = storage.PAYLOAD_TOTAL // 3
        self.coverage["0002"]["sequence-0.sqlite"]["bytes"] = storage.PAYLOAD_TOTAL - storage.PAYLOAD_TOTAL // 3
        self.coverage["0000"]["plan.json"]["bytes"] = storage.NATIVE_TOTAL - storage.PAYLOAD_TOTAL
        self.docs = {f"replay-rank{rank}.json": {sid: self.coverage[sid]
                     for sid in storage.SEQUENCES[rank::4]} for rank in range(4)}

    def test_gate_consumes_serial_peak_not_full_cohort(self):
        result = gate.low_retention_capacity(self.args, self.docs)
        expected = self.coverage["0002"]["sequence-0.sqlite"]["bytes"]
        self.assertEqual(result["peak_payload_bytes"], expected)
        self.assertEqual(result["required_additional_bytes"], expected + storage.ORACLE_TOTAL + self.args.reserve_bytes)
        self.assertEqual(result["concurrency"], 1)
        self.assertEqual(result["low_disk_runner_sha256"], self.args.low_disk_runner_sha256)

    def test_gate_rejects_module_source_change_before_import(self):
        self.args.storage_module_sha256 = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "storage module source pin"):
            gate.low_retention_capacity(self.args, self.docs)

    def test_gate_rejects_missing_sequence(self):
        self.docs["replay-rank0.json"].pop("0000")
        with self.assertRaises(RuntimeError):
            gate.low_retention_capacity(self.args, self.docs)


if __name__ == "__main__":
    unittest.main()
