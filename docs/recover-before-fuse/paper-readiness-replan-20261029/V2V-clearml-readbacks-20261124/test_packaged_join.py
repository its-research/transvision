import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collect_verified_coverage as coverage


class PackagedJoin(unittest.TestCase):
    def test_whole_unit_requires_frozen_package_and_original_checks(self):
        parent_id = "1" * 32
        child_id = "2" * 32
        original = "def run(root):\n    route=stage_controls(root);assert sha(route)==FRESH_ROUTE\n"
        packaged = coverage.stage_frozen_semantic_entry(original)
        pin = coverage.digest(original.encode())
        parent = dict(id=parent_id, project="fixture", status="created", script=dict(diff=original))
        with tempfile.TemporaryDirectory() as tmp, patch.object(coverage, "BATCHES", {parent_id: ([14], pin)}):
            for source, valid in [(packaged, True), (original, False),
                                  (packaged.replace("assert sha(route)==FRESH_ROUTE", "pass"), False)]:
                child = dict(id=child_id, project="fixture", parent=parent_id, script=dict(diff=source))
                child_pin = coverage.digest(source.encode())
                record = dict(parent=parent_id, parent_sha256=pin, task=child_id, source_sha256=child_pin, units=[14])
                lookup = {parent_id: parent, child_id: child}.__getitem__
                with self.subTest(valid=valid, pin=child_pin):
                    if valid:
                        self.assertEqual(coverage.subset_batches(Path(tmp), lookup, record), {child_id: ([14], child_pin)})
                    else:
                        with self.assertRaises(AssertionError):
                            coverage.subset_batches(Path(tmp), lookup, record)
