"""No launches: test actual held gates and disposable duplicate/failure markers."""
from pathlib import Path
import importlib.util
import tempfile
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, P/(name+'.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


control = load('advance_one_local_storage_once')
collector = load('collect_local_storage_once')


class SerialStorage(unittest.TestCase):
    def test_real_prior17_is_not_yet_admitted(self):
        with patch.object(control.subprocess, 'Popen', side_effect=AssertionError('Must not launch')):
            manifest, result = control.inspect()
        self.assertEqual(result['held'], 'prior17_terminal_and_full_collection_required')
        self.assertFalse(result['upstream']['ready'])
        self.assertEqual(len(manifest['entries']), 5)
        self.assertTrue(all(s['state']=='not_started' for s in result['states']))

    def test_prospective_selector_requires_prior_gate_and_preserves_small_source_order(self):
        # Synthetic prior completion is used only in this in-memory control;
        # never emitted as an actual prior receipt or execution permission.
        with patch.object(control, 'upstream_gate', return_value={'ready': True}), \
             patch.object(control.subprocess, 'Popen', side_effect=AssertionError('Must not launch')):
            _, result = control.inspect()
        self.assertEqual(result['next_sequence'], '0023')
        self.assertFalse(result['new_numeric_execution'])

    def test_existing_or_failed_attempt_holds_the_whole_new_series(self):
        original = control.completed_storage
        for failed in (False, True):
            with self.subTest(failed=failed), tempfile.TemporaryDirectory(dir=P) as tmp:
                folder = Path(tmp)
                if failed:
                    (folder/'attempt-once').mkdir()
                    (folder/'attempt-once/failure.json').write_text('{}')
                else:
                    (folder/'launch.json').write_text('{}')
                def state(actual_folder, prep, **kwargs):
                    return original(folder if prep['sequence']=='0023' else actual_folder, prep, **kwargs)
                with patch.object(control, 'upstream_gate', return_value={'ready': True}), \
                     patch.object(control, 'completed_storage', side_effect=state), \
                     patch.object(control.subprocess, 'Popen', side_effect=AssertionError('Must not launch')):
                    _, result = control.inspect()
                self.assertEqual(result['held'], 'inspect_existing_attempt_no_retry_or_skip')

    def test_frozen_helper_digest_mismatch_rejected(self):
        with self.assertRaises(AssertionError):
            control.module(control.UPSTREAM/'advance_one_local_storage_once.py', '0'*64, 'bad_pin')

    def test_real_unstarted_collection_is_not_qualification(self):
        result = collector.collect('0023')
        self.assertEqual(result['state'], 'not_started')
        self.assertTrue(result['no_attempt_started_or_retried'])
        self.assertFalse((P/'sequence0023/attempt-once').exists())


if __name__ == '__main__':
    unittest.main()
