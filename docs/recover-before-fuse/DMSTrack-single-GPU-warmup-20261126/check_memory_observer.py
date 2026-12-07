"""Synthetic remote-only controls. Does not import numpy/torch or native code."""
import io
import json
import pathlib
import tempfile
import types
import unittest
from memory_observer import MemoryObserver, proc_kib, read_cgroup


class Controls(unittest.TestCase):
    def observer(self):
        return MemoryObserver(io.StringIO(), interval=0.25)

    def test_process_units(self):
        self.assertEqual(proc_kib('Rss: 4 kB\nPss: 3 kB\nThreads: 2\n'),
                         {'Rss': 4096, 'Pss': 3072})

    def test_unknown_cgroup_not_unlimited(self):
        self.assertEqual(read_cgroup(None)['scope'], 'unmapped')
        self.assertNotIn('memory.max', read_cgroup(None))

    def test_cgroup_categories_remain_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            for key, value in {'memory.current': '64', 'memory.peak': '96',
                               'memory.max': 'max', 'memory.stat': 'anon 40\nfile 24\n',
                               'memory.events': 'oom 0\noom_kill 0\n'}.items():
                (root/key).write_text(value)
            row = read_cgroup(directory)
            self.assertEqual(row['memory.stat'], {'anon': 40, 'file': 24})
            self.assertEqual(row['memory.peak'], 96)
            self.assertFalse(row['exclusive_process_accounting'])
            self.assertIn('unavailable', row['memory.events.local'])

    def test_loader_identity_arguments_and_return(self):
        token = object()
        seen = []
        def original(*args, **kwargs):
            seen.append((args, kwargs))
            return token
        module = types.SimpleNamespace(load=original)
        observer = self.observer()
        with observer.loader(module, 'load', 'fixture'):
            self.assertIs(module.load(token, flag=token), token)
        self.assertIs(module.load, original)
        self.assertEqual(seen, [((token,), {'flag': token})])

    def test_original_exception_and_restore(self):
        expected = ValueError('synthetic')
        def original():
            raise expected
        module = types.SimpleNamespace(load=original)
        with self.assertRaises(ValueError) as caught:
            with self.observer().loader(module, 'load', 'fixture'):
                module.load()
        self.assertIs(caught.exception, expected)
        self.assertIs(module.load, original)

    def test_frame_and_core_order(self):
        observer = self.observer()
        with observer.frame('0087', 12):
            with observer.core():
                pass
        rows = [json.loads(line) for line in observer.output.getvalue().splitlines()]
        self.assertEqual([r['phase'] for r in rows], ['frame_before',
                         'tracking_core_before', 'tracking_core_after', 'frame_after'])
        self.assertTrue(all(r['frame'] == {'sequence': '0087', 'frame': 12} for r in rows))
        self.assertIsNone(observer.frame_identity)

    def test_foreign_loader_not_overwritten(self):
        module = types.SimpleNamespace(load=lambda: None)
        replacement = lambda: 'foreign'
        with self.assertRaises(RuntimeError):
            with self.observer().loader(module, 'load', 'fixture'):
                module.load = replacement
        self.assertIs(module.load, replacement)

    def test_worker_closes_and_records_terminal(self):
        observer = self.observer()
        with observer:
            pass
        self.assertFalse(observer.thread.is_alive())
        rows = [json.loads(line) for line in observer.output.getvalue().splitlines()]
        self.assertEqual(rows[-1]['phase'], 'observer_exit')
        self.assertIsNone(rows[-1]['detail']['native_exception'])
        self.assertTrue(all(r['timing_is_diagnostic_only'] for r in rows))


if __name__ == '__main__':
    unittest.main(verbosity=2)
