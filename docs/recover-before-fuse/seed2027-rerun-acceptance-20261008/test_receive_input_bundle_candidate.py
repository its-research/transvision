import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from receive_input_bundle_candidate import receive, readback


class BundleControls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / 'bundle'
        self.manifest = {'files': [
            {'bundle_relative_path': 'a/one', 'bytes': 3,
             'sha256': hashlib.sha256(b'abc').hexdigest()},
            {'bundle_relative_path': 'b/two', 'bytes': 2,
             'sha256': hashlib.sha256(b'de').hexdigest()}], 'total_bytes': 5}

    def receive(self, data=b'abcde'):
        return receive(io.BytesIO(data), self.root, self.manifest, max_bytes=5)

    def test_valid_and_independent_readback(self):
        result = self.receive()
        self.assertEqual(result['verified_bytes'], 5)
        self.assertEqual(result, readback(self.root, self.manifest, max_bytes=5))

    def test_truncated_preserved(self):
        with self.assertRaisesRegex(ValueError, 'truncated'):
            self.receive(b'abcd')
        self.assertEqual((self.root/'a/one').read_bytes(), b'abc')
        self.assertEqual((self.root/'b/two').read_bytes(), b'd')

    def test_corrupt_preserved(self):
        with self.assertRaisesRegex(ValueError, 'SHA mismatch'):
            self.receive(b'abXde')
        self.assertEqual((self.root/'a/one').read_bytes(), b'abX')

    def test_extra_bytes_rejected(self):
        with self.assertRaisesRegex(ValueError, 'trailing'):
            self.receive(b'abcdeX')
        self.assertTrue(self.root.exists())

    def test_no_overwrite(self):
        self.receive()
        with self.assertRaisesRegex(ValueError, 'new nonsymlink'):
            self.receive()
        self.assertEqual((self.root/'a/one').read_bytes(), b'abc')

    def test_traversal_rejected_before_creation(self):
        self.manifest['files'][0]['bundle_relative_path'] = '../escape'
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            self.receive()
        self.assertFalse(self.root.exists())

    def test_duplicate_and_parent_collision(self):
        for name in ('a/one', 'a', 'a/one/child'):
            self.manifest['files'][1]['bundle_relative_path'] = name
            with self.assertRaises(ValueError):
                self.receive()
            self.assertFalse(self.root.exists())

    def test_cap_rejected_before_creation(self):
        with self.assertRaisesRegex(ValueError, 'cap'):
            receive(io.BytesIO(b'abcde'), self.root, self.manifest, max_bytes=4)
        self.assertFalse(self.root.exists())

    def test_changed_stored_bytes_rejected(self):
        self.receive()
        (self.root/'b/two').write_bytes(b'dX')
        with self.assertRaisesRegex(ValueError, 'readback'):
            readback(self.root, self.manifest, max_bytes=5)

    def test_symlink_member_rejected(self):
        self.receive()
        (self.root/'b/two').unlink()
        (self.root/'b/two').symlink_to(self.root/'a/one')
        with self.assertRaisesRegex(ValueError, 'special'):
            readback(self.root, self.manifest, max_bytes=5)


if __name__ == '__main__':
    unittest.main()
