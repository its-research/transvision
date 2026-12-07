"""Local process-lifecycle controls; no real Docker job or experiment input."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import guard_first_container_supervisor_candidate as candidate


class Controls(unittest.TestCase):
    def test_lowercase_missing_object(self):
        from types import SimpleNamespace
        with patch.object(candidate.subprocess, 'run', return_value=SimpleNamespace(
                returncode=1, stdout='[]\n', stderr='error: no such object: synthetic')):
            self.assertIsNone(candidate.inspect_candidate('synthetic'))

    def test_daemon_error_is_not_absence(self):
        from types import SimpleNamespace
        with patch.object(candidate.subprocess, 'run', return_value=SimpleNamespace(
                returncode=1, stdout='', stderr='permission denied')):
            with self.assertRaises(RuntimeError):
                candidate.inspect_candidate('synthetic')

    def test_container_exit_is_authority(self):
        self.assertEqual(candidate.wait_for_container(17, 100,
            now=lambda: 50, wait=lambda *args: ([17], [], [])), 'container_exited')

    def test_expired_wall(self):
        self.assertEqual(candidate.wait_for_container(17, 100,
            now=lambda: 101, wait=lambda *args: ([], [], [])), 'deadline_reached')

    def test_spurious_wait_return_does_not_end_container(self):
        times = iter([50, 51, 52])
        replies = iter([( [], [], []), ([17], [], [])])
        self.assertEqual(candidate.wait_for_container(17, 100,
            now=lambda: next(times), wait=lambda *args: next(replies)), 'container_exited')

    def test_request_exact_bytes(self):
        read, write = os.pipe()
        try:
            value = {'synthetic': True, 'n': 3}
            candidate.send_request(write, value, time.time()+1)
            self.assertEqual(json.loads(os.read(read, 4096)), value)
        finally:
            os.close(read)
            os.close(write)

    def test_no_write_after_deadline(self):
        read, write = os.pipe()
        try:
            with self.assertRaises(TimeoutError):
                candidate.send_request(write, {}, time.time()-1)
            os.set_blocking(read, False)
            with self.assertRaises(BlockingIOError):
                os.read(read, 1)
        finally:
            os.close(read)
            os.close(write)

    def test_oversized_request_rejected(self):
        with self.assertRaises(ValueError):
            candidate.send_request(-1, {'data': 'x'*1024**2}, time.time()+1)

    def test_nonfinite_request_rejected(self):
        with self.assertRaises(ValueError):
            candidate.send_request(-1, {'data': float('nan')}, time.time()+1)


if __name__ == '__main__':
    unittest.main()
