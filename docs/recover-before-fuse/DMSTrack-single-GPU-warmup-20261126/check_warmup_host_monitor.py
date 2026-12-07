"""Synthetic host-monitor controls. No processes, cgroups or GPUs are read."""
import copy
import sys
import unittest

from warmup_host_monitor import (GPU_UUID, MEMORY_CAP, GPU_processes, expected_cgroup,
                                 key_values, process_start_ticks, violations)


def fixture():
    return {'cgroup': {'memory.max': MEMORY_CAP, 'memory.swap.max': 0,
                      'memory.current': 100, 'memory.peak': 200,
                      'memory.events': {'max': 0, 'oom': 0, 'oom_kill': 0},
                      'cpu.max': [200000, 100000], 'pids.max': 128},
            'owned_processes': [{'RSS_bytes': 100, 'RSS_high_water_bytes': 150}],
            'GPU': {'UUID': GPU_UUID, 'free_bytes': 3 * 1024**3,
                    'processes': {'owned': [{'PID': 42, 'resident_bytes': 1024}],
                                  'desktop': [{'PID': 10, 'resident_bytes': 132 * 1024**2}], 'unexpected': []}},
            'host_available_RAM_bytes': MEMORY_CAP, 'data_free_bytes': 10 * 1024**3,
            'native_output_bytes': 200, 'control_output_bytes': 200}


class Controls(unittest.TestCase):
    def test_original_caps_and_explicit_desktop(self):
        self.assertEqual(violations(fixture()), [])

    def test_cgroup_OOM_and_max_are_not_ignored(self):
        for event in ('max', 'oom', 'oom_kill'):
            row = fixture();row['cgroup']['memory.events'][event] = 1
            self.assertIn('owned_cgroup_limit_or_OOM_event', violations(row))

    def test_missing_memory_is_not_zero(self):
        row = fixture();row['cgroup']['memory.max'] = None
        with self.assertRaisesRegex(ValueError, 'counter'):
            violations(row)

    def test_CPU_contract_change_rejected(self):
        row = fixture();row['cgroup']['cpu.max'] = [400000, 100000]
        self.assertIn('original_CPU_or_process_contract_differs', violations(row))

    def test_physical_GPU_residency_cap(self):
        row = fixture();row['GPU']['processes']['owned'][0]['resident_bytes'] = MEMORY_CAP + 1
        self.assertIn('owned_physical_GPU_residency_exceeded', violations(row))

    def test_unknown_GPU_process_rejected(self):
        row = fixture();row['GPU']['processes']['unexpected'] = [{'PID': 99, 'resident_bytes': 1}]
        self.assertIn('unexpected_GPU_process', violations(row))

    def test_source_GPU_identity_rejected(self):
        row = fixture();row['GPU']['UUID'] = 'GPU-other'
        with self.assertRaisesRegex(ValueError, 'identity'):
            violations(row)

    def test_GPU_reserve_and_output_budgets(self):
        row = fixture();row['GPU']['free_bytes'] = 0;row['native_output_bytes'] = 2 * 1024**3 + 1
        self.assertIn('original_GPU_free_reserve_violated', violations(row))
        self.assertIn('original_native_output_budget_exceeded', violations(row))

    def test_GPU_PID_classification(self):
        text = '\n'.join(GPU_UUID + ', ' + str(pid) + ', 1' for pid in (42, 10, 99))
        parsed = GPU_processes(text, GPU_UUID, {42: 20}, {10: 5})
        self.assertEqual([x['PID'] for x in parsed['owned']], [42])
        self.assertEqual([x['PID'] for x in parsed['desktop']], [10])
        self.assertEqual([x['PID'] for x in parsed['unexpected']], [99])

    def test_GPU_missing_and_duplicate_rows_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            GPU_processes(GPU_UUID + ', 42, N/A', GPU_UUID, {}, {})
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            GPU_processes((GPU_UUID + ', 42, 1\n') * 2, GPU_UUID, {}, {})

    def test_other_task_cgroup_rejected(self):
        with self.assertRaisesRegex(ValueError, 'newly named'):
            expected_cgroup('/sys/fs/cgroup/example', 'teacher2027.service', 1000)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            expected_cgroup('/sys/fs/cgroup/example', 'rbf-dmstrack-warmup-fixture.service', 1000)

    def test_duplicate_cgroup_counter_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            key_values('max 0\nmax 1\n')

    def test_PID_stat_name_parentheses(self):
        tail = ['S'] + ['0'] * 18 + ['12345']
        self.assertEqual(process_start_ticks('42 (fixture ) name) ' + ' '.join(tail), 42), 12345)
        with self.assertRaisesRegex(ValueError, 'identity'):
            process_start_ticks('41 (fixture) ' + ' '.join(tail), 42)


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('execute controls on 216 only')
    unittest.main(verbosity=2)
