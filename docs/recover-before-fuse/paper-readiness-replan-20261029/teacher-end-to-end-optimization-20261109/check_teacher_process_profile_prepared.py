"""Synthetic checks only. Run on112; never imports real numerical sources."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from teacher_process_profile_prepared import ProcessProfile


class Controls(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def profile(self, **kwargs):
        return ProcessProfile(self.root, 'parent', **kwargs)

    def test_return_object_and_arguments_preserved(self):
        p = self.profile(); result = object()
        self.assertIs(p.invoke(lambda x, *, y: y, 9, y=result), result)
        self.assertIsNone(sys.getprofile())

    def test_exception_object_preserved(self):
        p = self.profile(); error = ValueError('original failure')
        def fail():
            raise error
        with self.assertRaises(ValueError) as raised:
            p.invoke(fail)
        self.assertIs(raised.exception, error)
        r = json.loads(p.checkpoint(final=True).read_text())
        self.assertEqual(r['failed_invocations'], 1)
        self.assertIsNone(sys.getprofile())

    def test_full_rows_and_checkpoint_coverage(self):
        p = self.profile(checkpoint_calls=1)
        def inner():
            return sum(range(10))
        for _ in range(3):
            self.assertEqual(p.invoke(inner), 45)
        r = json.loads(p.checkpoint(final=True, cache_stats={'hits': 2}).read_text())
        self.assertEqual(r['completed_invocations'], 3)
        self.assertTrue(any(x['function'] == 'inner' and x['total_calls'] == 3
                            for x in r['function_rows']))
        self.assertEqual(len(list(p.output.glob('*.json'))), 4)
        self.assertFalse(r['formal_performance_result'])
        self.assertFalse(r['all_worker_coverage_proven'])

    def test_no_overwrite(self):
        self.profile()
        with self.assertRaises(FileExistsError):
            self.profile()

    def test_closed_profile_rejected(self):
        p = self.profile(); p.checkpoint(final=True)
        with self.assertRaises(RuntimeError): p.invoke(lambda: None)
        with self.assertRaises(RuntimeError): p.checkpoint(final=True)

    def test_nested_invocation_rejected(self):
        p = self.profile()
        with self.assertRaises(RuntimeError): p.invoke(lambda: p.invoke(lambda: None))
        self.assertFalse(p.active)

    def test_process_identity_rejected(self):
        p = self.profile()
        with patch('teacher_process_profile_prepared.os.getpid', return_value=-1):
            with self.assertRaises(RuntimeError): p.invoke(lambda: None)

    def test_thread_identity_rejected(self):
        p = self.profile()
        with patch('teacher_process_profile_prepared.threading.get_ident', return_value=-1):
            with self.assertRaises(RuntimeError): p.checkpoint(final=True)

    def test_existing_profiler_preserved(self):
        p = self.profile()
        def observer(*args): pass
        sys.setprofile(observer)
        try:
            with self.assertRaises(RuntimeError): p.invoke(lambda: None)
            self.assertIs(sys.getprofile(), observer)
        finally:
            sys.setprofile(None)

    def test_invalid_cache_counter_rejected(self):
        p = self.profile()
        for counters in ({'hits': -1}, {'hits': True}, {'hits': float('nan')}):
            with self.assertRaises(ValueError): p.checkpoint(final=True, cache_stats=counters)

    def test_symlink_output_rejected(self):
        link = self.root / 'link'; link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError): ProcessProfile(link, 'worker')

    def test_linux_only(self):
        with patch('teacher_process_profile_prepared.sys.platform', 'darwin'):
            with self.assertRaises(RuntimeError): self.profile()


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('Synthetic controls run only on112/Linux')
    unittest.main()
