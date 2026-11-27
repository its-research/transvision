"""Synthetic timing controls, Linux only, no real numerical functions."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from teacher_call_timing_prepared import CallTiming


class Controls(unittest.TestCase):
    def test_nested_exclusive_accounting(self):
        observer = CallTiming()
        inner = observer.wrap('inner', lambda: 5)
        outer = observer.wrap('outer', lambda: inner() + 1)
        with patch('teacher_call_timing_prepared.time.perf_counter', side_effect=[0., 1., 3., 5.]), patch('teacher_call_timing_prepared.time.thread_time', side_effect=[0., .5, 1.5, 2.]):
            self.assertEqual(outer(), 6)
        rows = observer.report()['functions']
        self.assertEqual(rows['outer']['inclusive_wall'], 5.)
        self.assertEqual(rows['outer']['exclusive_wall'], 3.)
        self.assertEqual(rows['inner']['inclusive_wall'], 2.)
        self.assertEqual(rows['outer']['exclusive_thread_CPU'], 1.)

    def test_exception_and_restore(self):
        def failure(): raise ArithmeticError('synthetic')
        owner = SimpleNamespace(run=failure)
        observer = CallTiming()
        with self.assertRaises(ArithmeticError):
            with observer.installed([('failure', owner, 'run')]): owner.run()
        self.assertIs(owner.run, failure)
        self.assertEqual(observer.report()['functions']['failure']['failures'], 1)

    def test_binding_tampering_rejected_and_restored(self):
        original = lambda: 1
        owner = SimpleNamespace(run=original)
        with self.assertRaises(RuntimeError):
            with CallTiming().installed([('run', owner, 'run')]): owner.run = lambda: 2
        self.assertIs(owner.run, original)

    def test_cross_process_observation_rejected(self):
        observer = CallTiming()
        function = observer.wrap('run', lambda: 1)
        observer.pid = -1
        with self.assertRaises(RuntimeError): function()


if __name__ == '__main__':
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux with assertions required; no Mac computation')
    unittest.main()
