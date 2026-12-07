"""Boundary and eviction controls for byte-slice caching."""
import hashlib
import io
import random
import unittest
from segmented_page_cache_candidate import SegmentedPageCache


class Controls(unittest.TestCase):
    def fixture(self):
        raw=random.Random(2027).randbytes(5*1024**2+17)
        pages=SegmentedPageCache(io.BytesIO(b'prefix'+raw),offset=6,size=len(raw),
            window_bytes=1024**2,max_cache_bytes=2*1024**2,max_read_bytes=1024**2,
            segment_bytes=65536)
        pages.verify_sha256(hashlib.sha256(raw).hexdigest())
        return raw,pages

    def test_exact_boundaries_and_eviction(self):
        raw,pages=self.fixture()
        rng=random.Random(3407)
        for offset,size in [(0,1),(65530,100),(1024**2-3,17),(len(raw)-17,17)]+[(rng.randrange(len(raw)-4096),4096) for _ in range(100)]:
            self.assertEqual(pages.read_at(offset,size),raw[offset:offset+size])
            self.assertEqual(sum(map(len,pages.cache.values())),pages.cache_bytes)
            self.assertLessEqual(pages.cache_bytes,2*1024**2)
        self.assertLessEqual(pages.peak_cache_bytes,2*1024**2)

    def test_hot_header_retained_without_its_entire_old_window(self):
        raw,pages=self.fixture()
        pages.read_at(0,4096)
        for block in range(1,5):
            pages.read_at(block*1024**2,4096)
            self.assertEqual(pages.read_at(0,4096),raw[:4096])
        before=pages.decode_prefetches
        pages.read_at(0,4096)
        self.assertEqual(pages.decode_prefetches,before)
        self.assertIn(0,pages.cache)
        self.assertNotIn(1,pages.cache)

    def test_full_reverification_and_wrong_SHA(self):
        raw,pages=self.fixture();pin=hashlib.sha256(raw).hexdigest()
        self.assertEqual(pages.verify_sha256(pin),pin)
        self.assertFalse(pages.cache);self.assertTrue(pages.segmented)
        with self.assertRaises(ValueError):pages.verify_sha256('0'*64)
        self.assertFalse(pages.verified);self.assertFalse(pages.segmented)

    def test_bad_subdivision_rejected(self):
        for segment in (True,0,4095,7000,8*1024**2):
            with self.assertRaises(ValueError):
                SegmentedPageCache(io.BytesIO(b'x'),offset=0,size=1,window_bytes=4*1024**2,
                    max_cache_bytes=64*1024**2,max_read_bytes=1024**2,segment_bytes=segment)


def run_controls():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Controls)
    result=unittest.TextTestRunner().run(suite);assert result.wasSuccessful()
    return {'tests':result.testsRun,'errors':len(result.errors),'failures':len(result.failures)}


if __name__=='__main__':run_controls()
