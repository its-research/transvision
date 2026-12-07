"""Unexecuted synthetic-only source stream controls; no real inputs or Docker."""
import hashlib
import io
import sys
import unittest
import verify0040_original7_stream_candidate as target


class StreamProtocol(unittest.TestCase):
    def specs(self):
        return [dict(path='synthetic/a', bytes=3, sha256=hashlib.sha256(b'a\x00b').hexdigest()),
                dict(path='synthetic/empty', bytes=0, sha256=hashlib.sha256(b'').hexdigest())]

    def test_positive_binary_empty_and_progress(self):
        progress = []
        result = target.read_files(self.specs(), io.BytesIO(b'a\x00b'), lambda x: progress.append(len(x)))
        self.assertEqual(progress, [1, 2])
        self.assertEqual(len(result), 2)

    def test_truncation_rejected(self):
        with self.assertRaises(AssertionError):
            target.read_files(self.specs(), io.BytesIO(b'a\x00'), lambda _: None)

    def test_mutated_source_rejected(self):
        with self.assertRaises(AssertionError):
            target.read_files(self.specs(), io.BytesIO(b'a\x00c'), lambda _: None)

    def test_trailing_bytes_rejected(self):
        with self.assertRaises(AssertionError):
            target.read_files(self.specs(), io.BytesIO(b'a\x00bx'), lambda _: None)

    def test_invalid_size_rejected(self):
        for bad in (-1, True, 1.0):
            with self.subTest(size=bad), self.assertRaises(AssertionError):
                specs = self.specs()
                specs[0]['bytes'] = bad
                target.read_files(specs, io.BytesIO(b'a\x00b'), lambda _: None)

    def test_wrong_expected_SHA_rejected(self):
        specs = self.specs()
        specs[0]['sha256'] = '0'*64
        with self.assertRaises(AssertionError):
            target.read_files(specs, io.BytesIO(b'a\x00b'), lambda _: None)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
