"""Synthetic memory receipt controls; no real model or GPU execution."""
import copy
import json
import pathlib
import sys
import tempfile
import unittest

from collect_warmup_memory import read_memory


def fixture():
    phases = ['observer_start', 'runtime_import_before', 'runtime_import_after']
    for _ in range(2):
        phases += ['checkpoint_deserialization_before', 'checkpoint_deserialization_after',
                   'original_weight_tensor_verification_before', 'original_weight_tensor_verification_after']
    phases += ['frame_before', 'tracking_core_before', 'tracking_core_after', 'frame_after', 'observer_exit']
    rows = []
    for index, phase in enumerate(phases):
        rows.append(dict(sample=index, elapsed_seconds=float(index), phase=phase,
                         frame={'sequence': 'fixture', 'frame': 0},
                         process_status={'VmRSS': 400}, process_smaps_rollup={'Pss': 300},
                         cuda_allocator={'allocated_bytes': 100, 'reserved_bytes': 200},
                         detail={'native_exception': None, 'sampler_error': None}))
    return rows


class Controls(unittest.TestCase):
    def check(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'synthetic.jsonl'
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            return read_memory(path, {('fixture', 0)})

    def test_complete_fixture(self):
        result = self.check(fixture())
        self.assertTrue(result['memory_frame_keys_exact_complete_no_duplicates'])
        self.assertEqual(result['sampled_process_and_allocator_peaks']['PSS_bytes'], 300)

    def test_missing_PSS_is_not_zero(self):
        rows = fixture();rows[0]['process_smaps_rollup'] = {'unavailable': 'PermissionError'}
        with self.assertRaisesRegex(ValueError, 'counter'):
            self.check(rows)

    def test_boolean_counter_rejected(self):
        rows = fixture();rows[0]['process_status']['VmRSS'] = True
        with self.assertRaisesRegex(ValueError, 'counter'):
            self.check(rows)

    def test_preinitialization_CUDA_absence_allowed(self):
        rows = fixture();rows[0].pop('cuda_allocator')
        self.check(rows)

    def test_native_frame_CUDA_absence_rejected(self):
        rows = fixture();next(row for row in rows if row['phase'] == 'frame_before').pop('cuda_allocator')
        with self.assertRaisesRegex(ValueError, 'CUDA counters'):
            self.check(rows)

    def test_duplicate_frame_rejected(self):
        rows = fixture()
        extra = copy.deepcopy(next(row for row in rows if row['phase'] == 'frame_before'))
        extra.update(sample=len(rows), elapsed_seconds=float(len(rows)))
        rows.append(extra)
        with self.assertRaisesRegex(ValueError, 'repeated memory frame'):
            self.check(rows)

    def test_reversed_core_rejected(self):
        rows = fixture()
        for row in rows:
            if row['phase'] == 'tracking_core_before':
                row['phase'] = 'tracking_core_after'
            elif row['phase'] == 'tracking_core_after':
                row['phase'] = 'tracking_core_before'
        with self.assertRaisesRegex(ValueError, 'reordered'):
            self.check(rows)

    def test_unknown_frame_rejected(self):
        rows = fixture();next(row for row in rows if row['phase'] == 'frame_after')['frame']['frame'] = 1
        with self.assertRaisesRegex(ValueError, 'unknown'):
            self.check(rows)

    def test_missing_frame_after_rejected(self):
        rows = [row for row in fixture() if row['phase'] != 'frame_after']
        for index, row in enumerate(rows):
            row['sample'] = index
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.check(rows)

    def test_sampler_terminal_error_rejected(self):
        rows = fixture();rows[-1]['detail']['sampler_error'] = 'OSError'
        with self.assertRaisesRegex(ValueError, 'terminal'):
            self.check(rows)

    def test_nonfinite_clock_rejected(self):
        rows = fixture();rows[2]['elapsed_seconds'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'ordering'):
            self.check(rows)

    def test_missing_weight_check_rejected(self):
        rows = fixture();rows[5]['phase'] = 'periodic'
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.check(rows)


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('execute controls on 216 only')
    unittest.main(verbosity=2)
