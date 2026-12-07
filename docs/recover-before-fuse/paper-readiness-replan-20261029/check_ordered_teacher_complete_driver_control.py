"""Synthetic integration-order tests, not real source/numerical acceptance.

Identity checks are explicitly mocked only in these synthetic fixtures; real
execution must retain the helper's original SHA gates. Never reads a database.
"""
from contextlib import contextmanager
import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location(
    'full_driver_candidate',Path(__file__).with_name('ordered_teacher_complete_driver_control.py'))
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


class Controls(unittest.TestCase):
    def storage_fixture(self, **changes):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        p=Path(tmp.name)/'synthetic-storage-report.json'
        proof={'source_sha256':helper.RAW_0087_SHA,'compact_sha256':'c'*64,
               'all_original_witness_bytes_independently_equal':True,
               'all_original_nonwitness_typed_tables_independently_equal':True,
               'schema_and_witness_key_order_preserved':True,
               'source_and_compact_files_preserved':True,
               'producer_codec_imported':False,'numeric_oracles_called':False,
               'original_database_physical_byte_identity':False,
               'scientific_acceptance':False,'full_teacher_target_acceptance':False,
               'witnesses':2,'tables':{'synthetic_table':{'rows':1}}}
        proof.update(changes);raw=json.dumps(proof,sort_keys=True).encode();p.write_bytes(raw)
        return p,hashlib.sha256(raw).hexdigest()

    def fixture(self, fail=False, opens=6):
        events=[];standard=object();proxy=object()
        original=lambda *args: {'synthetic':True}
        parent=SimpleNamespace(__file__='synthetic/trajectory.py',sqlite3=standard,
            numeric=SimpleNamespace(__file__='synthetic/numeric.py'),verify_database=original)
        @contextmanager
        def bind(*args):
            events.append('compact_enter');parent.sqlite3=proxy
            try:yield SimpleNamespace(open_count=opens)
            finally:
                self.assertIs(parent.verify_database,original)
                parent.sqlite3=standard;events.append('compact_exit')
        def adapt(module,path,pool):
            self.assertIs(module.sqlite3,proxy,'adapter must copy scoped compact binding')
            self.assertIs(module.verify_database,original)
            events.append('overlay_created')
            return lambda *args: {'synthetic_overlay':True}
        @contextmanager
        def pool(*args):
            events.append('pool_enter')
            try:yield object()
            finally:events.append('pool_exit')
        pool_module=ModuleType('synthetic_only_pool_for_order_controls')
        pool_module.CandidateVerifierPool=pool
        def verify(*args):
            events.append('original_complete_driver')
            self.assertIs(parent.sqlite3,proxy)
            if fail:raise RuntimeError('synthetic original-driver failure')
            return {'targets':{'events':20,'labels':15160}}
        recording=SimpleNamespace(RecordingPool=lambda pool,stream:pool)
        kwargs=dict(mode='candidate8',database=Path('synthetic.sqlite'),compact_sha='0'*64,
            driver=SimpleNamespace(verify_sequence=verify),refs={'trajectory':parent},
            admission=object(),progress=lambda value:None,pinned_modules=[],
            bind_compact_sqlite=bind,pool_module=pool_module,
            trajectory_adapter=SimpleNamespace(bind_original=adapt),recording_module=recording,
            reader_path=Path('synthetic-reader.py'),stream=SimpleNamespace(count=15160),
            independent_storage_report=Path('synthetic-only-report.json'),
            independent_storage_report_sha='0'*64)
        return kwargs,parent,original,standard,events,pool_module

    def run_fixture(self, kwargs, pool_module):
        with patch.object(helper,'require_storage_report'),patch.object(helper,'require_source'),patch.object(helper,'fingerprint',return_value=helper.READER_SHA),patch.dict(sys.modules,{pool_module.__name__:pool_module}):
            return helper.verify_complete_arm(**kwargs)

    def test_overlay_created_only_inside_compact_binding(self):
        kwargs,parent,original,standard,events,pool=self.fixture()
        result=self.run_fixture(kwargs,pool)
        self.assertEqual(events,['pool_enter','compact_enter','overlay_created',
                                 'original_complete_driver','compact_exit','pool_exit'])
        self.assertIs(parent.verify_database,original);self.assertIs(parent.sqlite3,standard)
        self.assertFalse(result['worker_CPU_included_in_parent_process_time'])

    def test_original_failure_restores_function_before_transport_cleanup(self):
        kwargs,parent,original,standard,events,pool=self.fixture(fail=True)
        with self.assertRaisesRegex(RuntimeError,'synthetic original-driver failure'):
            self.run_fixture(kwargs,pool)
        self.assertIs(parent.verify_database,original);self.assertIs(parent.sqlite3,standard)
        self.assertEqual(events[-2:],['compact_exit','pool_exit'])

    def test_missing_original_oracle_transport_rejected(self):
        kwargs,parent,original,standard,events,pool=self.fixture(opens=5)
        with self.assertRaisesRegex(ValueError,'all six original oracle transports'):
            self.run_fixture(kwargs,pool)
        self.assertIs(parent.verify_database,original);self.assertIs(parent.sqlite3,standard)

    def test_complete_synthetic_storage_metadata_bound(self):
        p,h=self.storage_fixture()
        self.assertEqual(helper.require_storage_report(p,h,'c'*64)['witnesses'],2)

    def test_wrong_raw_family_rejected_despite_matching_report_SHA(self):
        p,h=self.storage_fixture(source_sha256='d'*64)
        with self.assertRaisesRegex(ValueError,'physical identities'):
            helper.require_storage_report(p,h,'c'*64)

    def test_missing_full_witness_coverage_rejected(self):
        p,h=self.storage_fixture(all_original_witness_bytes_independently_equal=False)
        with self.assertRaisesRegex(ValueError,'complete independent storage coverage'):
            helper.require_storage_report(p,h,'c'*64)

    def test_storage_cannot_claim_raw_physical_identity(self):
        p,h=self.storage_fixture(original_database_physical_byte_identity=True)
        with self.assertRaisesRegex(ValueError,'storage-only independent evidence'):
            helper.require_storage_report(p,h,'c'*64)


if __name__=='__main__': unittest.main()
