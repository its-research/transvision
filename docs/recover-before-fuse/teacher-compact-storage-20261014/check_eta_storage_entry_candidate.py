"""Full synthetic archive/VFS entry controls, not real teacher acceptance."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import check_virtual_teacher_storage_qualification as baseline
from check_compact_verified_pages_candidate import fixture
from range_sqlite_candidate import canonical, digest
import run_virtual_teacher_storage_eta_candidate as candidate
from durable_eta_log_candidate import DurableETALog, read_verified


class Controls(baseline.Controls):
    def run_case(self, root, *, bad_pin=False, seal_failure=False):
        source, binding, member, _, _ = fixture(root)
        fetch = source.fetch
        source.close()
        binding.update(status='completed', task_id='synthetic-original-producer',
                       source_pins={'scanner':'synthetic-source-pin'})
        self.logs = []
        context = patch.object(candidate, 'seal_compressed',
            side_effect=ValueError('synthetic sealing failure')) if seal_failure else nullcontext()
        with context:
            return candidate.qualify(binding,
                binding_sha256='0'*64 if bad_pin else digest(canonical(binding)),
                expected_task_id=binding['task_id'],
                expected_archive_sha256=binding['block_manifest']['sha256'],
                expected_scan_source_pins=binding['source_pins'], member_name=member,
                fetch=fetch, destination=root/'qualified', max_compact_bytes=4*1024**2,
                progress=self.logs.append)

    def test_full_entry_stage_coverage_and_cache_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            result = self.run_case(root)
            terminals = {r['stage']:r for r in self.logs if r.get('outcome')=='completed'}
            for stage in ('original_gzip_index', 'source_SQLite_integrity',
                          'compact_SQLite_integrity', 'independent_table_digest:events',
                          'independent_table_digest:meta', 'independent_compact_witnesses',
                          'compact_output_SHA', 'own_scratch_SHA_before_release'):
                self.assertIn(stage, terminals)
            self.assertEqual(terminals['independent_compact_witnesses']['completed'], 24)
            self.assertTrue(result['read_metrics']['cache_released_before_any_compact_creation'])
            self.assertFalse((root/'qualified/selected-source-pages.cache').exists())
            for record in terminals.values():
                self.assertIn('observed_at', record)
                self.assertIn('eta_unknown_reason', record)
                self.assertFalse(record['scientific_acceptance'])

    def test_full_entry_logs_survive_independent_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            writer = DurableETALog(root/'eta.jsonl', attempt_id='synthetic-entry', max_bytes=1024**2)
            qualify = candidate.qualify
            def observed(*args, **kwargs):
                original_emit = kwargs['progress']
                def emit(record):
                    if 'eta_method' in record:
                        writer.emit(record)
                    original_emit(record)
                kwargs['progress'] = emit
                return qualify(*args, **kwargs)
            try:
                with patch.object(candidate, 'qualify', observed):
                    self.run_case(root)
                retained = {'attempt_id':'synthetic-entry','sequence':writer.sequence,'sha256':writer.head}
            finally:
                writer.close()
            records, head = read_verified(root/'eta.jsonl', attempt_id='synthetic-entry',
                                         max_bytes=1024**2, previous_head=retained)
            self.assertEqual(head, retained)
            self.assertGreater(len(records), 20)
            self.assertEqual(records[-1]['stage'], 'own_scratch_SHA_before_release')
            self.assertEqual(records[-1]['outcome'], 'completed')

    def test_seal_hook_is_exercised_after_cache_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seal = candidate.seal_compressed
            seen = []
            def checked(*args, **kwargs):
                seen.append(True)
                self.assertFalse((root/'qualified/selected-source-pages.cache').exists())
                return seal(*args, **kwargs)
            with patch.object(candidate, 'seal_compressed', checked):
                self.run_case(root)
            self.assertEqual(seen, [True])

    def test_logger_failure_preserves_outputs_without_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            periodic = candidate.PeriodicStage
            def broken(stage, emit, **kwargs):
                def fail(record):
                    raise OSError('synthetic log sink failure')
                return periodic(stage, fail, **kwargs)
            with patch.object(candidate, 'PeriodicStage', broken):
                with self.assertRaisesRegex(OSError, 'log sink failure'):
                    self.run_case(root)
            self.assertTrue((root/'qualified').exists())
            self.assertFalse((root/'qualified/terminal.json').exists())


def run_controls():
    result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    if not result.wasSuccessful():
        raise AssertionError('full ETA entry controls failed')
    return {'tests':result.testsRun, 'scientific_acceptance':False,
            'real_large_database_qualified':False, 'scope':'synthetic archive/VFS full entry'}


if __name__ == '__main__':
    run_controls()
