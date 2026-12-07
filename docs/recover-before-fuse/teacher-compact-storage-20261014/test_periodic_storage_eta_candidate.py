import threading
import unittest
from periodic_storage_eta_candidate import PeriodicStage


class PeriodicControls(unittest.TestCase):
    def test_blocked_work_has_logs_but_not_invented_progress(self):
        seen = threading.Event()
        logs = []
        def emit(r):
            logs.append(r)
            if r.get('periodic_observation'):
                seen.set()
        with PeriodicStage('integrity', emit, interval=.01) as stage:
            self.assertTrue(seen.wait(1))
            self.assertEqual(logs[-1]['completed'], 0)
            self.assertIsNone(logs[-1]['eta_seconds'])
            self.assertIsNone(logs[-1]['seconds_since_actual_progress'])
        self.assertFalse(stage.thread.is_alive())
        self.assertEqual(logs[-1]['outcome'], 'completed')
        self.assertFalse(logs[-1]['scientific_acceptance'])

    def test_original_failure_stays_failure(self):
        logs = []
        with self.assertRaisesRegex(ValueError, 'original failure'):
            with PeriodicStage('copy', logs.append, interval=.01):
                raise ValueError('original failure')
        self.assertEqual(logs[-1]['outcome'], 'failed')

    def test_sink_failure_prevents_success(self):
        seen = threading.Event()
        def emit(r):
            if r.get('periodic_observation'):
                seen.set()
                raise OSError('sink unavailable')
        with self.assertRaisesRegex(RuntimeError, 'ETA reporting failed'):
            with PeriodicStage('copy', emit, interval=.01):
                self.assertTrue(seen.wait(1))

    def test_bound_count_and_no_post_terminal_updates(self):
        logs = []
        with PeriodicStage('copy', logs.append, total=10, unit='rows') as stage:
            stage.advance(10)
        self.assertEqual(logs[-1]['eta_seconds'], 0)
        with self.assertRaises(RuntimeError):
            stage.advance(10)

    def test_incomplete_work_is_not_completed(self):
        with self.assertRaises(ValueError):
            with PeriodicStage('copy', lambda r: None, total=10, unit='rows'):
                pass


if __name__ == '__main__':
    unittest.main()
