"""Read geometry, phase transition and rejection controls."""
import hashlib
import io
import random
import unittest

from phase_window_pages_candidate import PhaseWindowPages


class Controls(unittest.TestCase):
    def fixture(self, window=65536):
        raw = random.Random(1337).randbytes(3*1024**2+17)
        pages = PhaseWindowPages(io.BytesIO(b'prefix'+raw), offset=6, size=len(raw),
            window_bytes=4*1024**2, max_cache_bytes=64*1024**2,
            max_read_bytes=1024**2, random_window_bytes=window)
        return raw, pages

    def test_exact_reads_after_full_SHA(self):
        raw, pages = self.fixture()
        expected = hashlib.sha256(raw).hexdigest()
        self.assertEqual(pages.verify_sha256(expected), expected)
        self.assertTrue(pages.verified)
        self.assertEqual(pages.window, 65536)
        self.assertFalse(pages.cache)
        for offset, size in [(0,100),(65530,100),(2*1024**2-7,333),
                             (len(raw)-17,17),(len(raw),0)]:
            self.assertEqual(pages.read_at(offset,size), raw[offset:offset+size])
        self.assertLessEqual(pages.peak_cache_bytes,64*1024**2)

    def test_reverification_clears_different_geometry(self):
        raw,pages=self.fixture()
        pin=hashlib.sha256(raw).hexdigest();pages.verify_sha256(pin)
        pages.read_at(2*65536+1,100)
        self.assertTrue(pages.cache)
        self.assertEqual(pages.verify_sha256(pin),pin)
        self.assertFalse(pages.cache)
        self.assertEqual(pages.read_at(2*65536+1,100),raw[2*65536+1:2*65536+101])

    def test_wrong_full_SHA_cannot_admit(self):
        _,pages=self.fixture()
        with self.assertRaises(ValueError):pages.verify_sha256('0'*64)
        self.assertFalse(pages.verified)
        self.assertEqual(pages.window,4*1024**2)

    def test_window_and_request_bounds(self):
        for window in [True,0,4095,7000,8*1024**2]:
            with self.subTest(window=window),self.assertRaises(ValueError):self.fixture(window)
        raw,pages=self.fixture()
        for offset,size in [(-1,1),(len(raw),1),(0,1024**2+1)]:
            with self.assertRaises(ValueError):pages.read_at(offset,size)


def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result=unittest.TextTestRunner().run(suite)
    assert result.wasSuccessful()
    return {'tests':result.testsRun,'errors':len(result.errors),'failures':len(result.failures)}


if __name__ == '__main__':run_controls()
