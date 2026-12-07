import hashlib
import io
import threading
from types import SimpleNamespace
import unittest
from sha_eta_pages_candidate import SHAETAObserver


class OriginalHash:
    def __init__(self):
        self.data = b'abcdefghijklmnop'
        self.size = len(self.data)
        self.verified = False
        self.calls = []
        self.now = 0

    def read_at(self, offset, amount):
        self.calls.append((offset, amount))
        self.now += 40
        return self.data[offset:offset+amount]

    def verify_sha256(self, expected):
        h = hashlib.sha256()
        for offset in range(0, self.size, 4):
            h.update(self.read_at(offset, 4))
        if h.hexdigest() != expected:
            raise ValueError('hash mismatch')
        self.verified = True
        return h.hexdigest()


class Observed(SHAETAObserver, OriginalHash):
    def __init__(self):
        super().__init__()
        self.logs = []
        self.eta_emit = self.logs.append
        self.eta_clock = lambda: self.now
        self.eta_wall_clock = lambda: 1000+self.now


class SHAControls(unittest.TestCase):
    def test_blocked_sha_read_emits_zero_progress_until_read_returns(self):
        seen = threading.Event()
        logs = []
        class SlowSource(OriginalHash):
            def read_at(self, offset, amount):
                if offset == 0 and not seen.wait(1):
                    raise AssertionError('periodic log missing during blocked read')
                return super().read_at(offset, amount)
        class SlowObserved(SHAETAObserver, SlowSource):
            eta_interval = .01
        pages = SlowObserved()
        def emit(r):
            logs.append(r)
            if r.get('periodic_observation'):
                seen.set()
        pages.eta_emit = emit
        pages.verify_sha256(hashlib.sha256(pages.data).hexdigest())
        blocked = next(r for r in logs if r.get('periodic_observation'))
        self.assertEqual(blocked['completed'], 0)
        self.assertIsNone(blocked['eta_seconds'])
        self.assertIsNone(blocked['seconds_since_actual_progress'])
        self.assertEqual(logs[-1]['completed'], pages.size)
        self.assertFalse(pages._sha_reporter.thread.is_alive())

    def test_real_clustered_sha_chain_restores_windows_and_header_checks(self):
        from sequential_sha_pages_candidate import SequentialSHASelectivePages
        class RealObserved(SHAETAObserver, SequentialSHASelectivePages):
            pass
        raw = bytearray(8192)
        raw[:16] = b'SQLite format 3\0'
        raw[16:18] = (4096).to_bytes(2, 'big')
        expected = hashlib.sha256(raw).hexdigest()
        cache = SimpleNamespace(source_bytes=len(raw), source_sha256=expected)
        pages = RealObserved(io.BytesIO(raw), offset=0, size=len(raw),
                             window_bytes=4*1024**2, max_cache_bytes=64*1024**2,
                             max_read_bytes=1024**2, disk_cache=cache)
        logs = []
        pages.eta_emit = logs.append
        self.assertEqual(pages.verify_sha256(expected), expected)
        self.assertEqual(pages.window, 4*1024**2)
        self.assertTrue(pages.cache_ready)
        self.assertEqual(logs[-1]['completed'], len(raw))
        pages.gzip = io.BytesIO(b'x'*len(raw))
        with self.assertRaises(ValueError):
            pages.verify_sha256(expected)
        self.assertEqual(pages.window, 4*1024**2)
        self.assertFalse(pages.cache_ready)
        self.assertFalse(pages.verified)

    def test_exact_algorithm_reads_and_result_preserved(self):
        old, new = OriginalHash(), Observed()
        expected = hashlib.sha256(old.data).hexdigest()
        self.assertEqual(old.verify_sha256(expected), new.verify_sha256(expected))
        self.assertEqual(old.calls, new.calls)
        self.assertEqual([r['completed'] for r in new.logs], [0,4,8,12,16,16])
        self.assertEqual(new.logs[1]['eta_seconds'], 120)
        self.assertEqual(new.logs[-1]['outcome'], 'completed')
        self.assertTrue(new.verified)

    def test_hash_failure_cannot_be_accepted(self):
        new = Observed()
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            new.verify_sha256('wrong')
        self.assertFalse(new.verified)
        self.assertEqual(new.logs[-1]['outcome'], 'failed')
        self.assertIsNone(new.logs[-1]['eta_seconds'])
        self.assertIsNone(new._sha_eta)

    def test_sqlite_random_reads_are_not_sha_progress(self):
        new = Observed()
        new.verify_sha256(hashlib.sha256(new.data).hexdigest())
        count = len(new.logs)
        self.assertEqual(new.read_at(7,3), b'hij')
        self.assertEqual(len(new.logs), count)

    def test_independent_second_sha_gets_fresh_counter(self):
        new = Observed()
        expected = hashlib.sha256(new.data).hexdigest()
        new.verify_sha256(expected)
        new.verify_sha256(expected)
        self.assertEqual(sum(r['outcome']=='completed' for r in new.logs), 2)


if __name__ == '__main__':
    unittest.main()
