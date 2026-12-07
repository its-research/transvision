import unittest
from storage_stage_eta_candidate import StageETA


class ETAControls(unittest.TestCase):
    def make(self, **kwargs):
        self.now = 0
        return StageETA('test', clock=lambda: self.now, wall_clock=lambda: 1000+self.now,
                        **kwargs)

    def test_bounded_rate_and_scope(self):
        e = self.make(total=100, unit='rows')
        self.now = 10
        r = e.report(20)
        self.assertEqual(r['eta_seconds'], 40)
        self.assertEqual(r['recent_rate_per_second'], 2)
        self.assertIn('this stage only', r['eta_scope'])
        self.assertFalse(r['scientific_acceptance'])

    def test_stale_progress_does_not_keep_old_eta(self):
        e = self.make(total=100, unit='rows')
        self.now = 10
        e.report(20)
        self.now = 140
        r = e.report()
        self.assertIsNone(r['eta_seconds'])
        self.assertEqual(r['seconds_since_actual_progress'], 130)

    def test_unknown_total_transport_never_becomes_eta(self):
        e = self.make(unit='cumulative_transport_bytes')
        self.now = 10
        r = e.report(1000000)
        self.assertIsNone(r['eta_seconds'])
        self.assertEqual(r['eta_unknown_reason'], 'work_total_unknown')

    def test_failure_and_false_completion(self):
        e = self.make(total=100, unit='rows')
        with self.assertRaises(ValueError):
            e.report(20, outcome='completed')
        self.assertIsNone(e.report(20, outcome='failed')['eta_seconds'])
        with self.assertRaises(ValueError):
            e.report(100)

    def test_counter_contract(self):
        e = self.make(total=100, unit='rows')
        e.report(10)
        for count in [9, 101, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                e.report(count)

    def test_completed_empty_stage(self):
        e = self.make(total=0, unit='rows')
        self.assertEqual(e.report(0, outcome='completed')['eta_seconds'], 0)


if __name__ == '__main__':
    unittest.main()
