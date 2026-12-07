"""Transport preservation/rejection checks; no real teacher acceptance."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from collect_with_precollection import copy_registered, load_collector


class ReuseControls(unittest.TestCase):
    def test_exact_copy_and_preserve_existing(self):
        payload = b"registered archive bytes"
        row = {"content_size": len(payload), "hash": hashlib.sha256(payload).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source, target = root / "source", root / "target"
            source.write_bytes(payload)
            result = copy_registered(source, target, row)
            self.assertEqual(result["sha256"], row["hash"])
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertNotEqual(source.stat().st_ino, target.stat().st_ino)
            with self.assertRaises(AssertionError):
                copy_registered(source, target, row)
            self.assertEqual(target.read_bytes(), payload)

    def test_corruption_symlinks_and_partial_preserved(self):
        payload = b"registered archive bytes"
        row = {"content_size": len(payload), "hash": hashlib.sha256(payload).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source, target = root / "source", root / "target"
            source.write_bytes(b"!" + payload[1:])
            with self.assertRaises(AssertionError):
                copy_registered(source, target, row)
            self.assertFalse(target.exists())
            self.assertEqual((root / "target.partial").read_bytes(), source.read_bytes())
            source.write_bytes(payload)
            with self.assertRaises(FileExistsError):
                copy_registered(source, target, row)
            link = root / "link"
            link.symlink_to(source)
            with self.assertRaises(AssertionError):
                copy_registered(link, root / "other", row)
            bad_parent = root / "alias"
            bad_parent.symlink_to(root, target_is_directory=True)
            with self.assertRaises(AssertionError):
                copy_registered(source, bad_parent / "other", row)

    def test_frozen_collector_is_still_terminal_gated(self):
        collector = load_collector()
        class LiveTask:
            status = "in_progress"
        with self.assertRaises(AssertionError):
            collector.registry(LiveTask())


if __name__ == "__main__":
    unittest.main()
