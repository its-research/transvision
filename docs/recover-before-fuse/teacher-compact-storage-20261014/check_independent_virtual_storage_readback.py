"""Independent-reader controls: exact rows, corrupted bytes, failed scratch."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from check_compact_verified_pages_candidate import fixture
from range_sqlite_candidate import canonical,digest
from run_virtual_teacher_storage_qualification import qualify

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools/event_track_v2x'))
from verify_virtual_teacher_storage import verify


class Controls(unittest.TestCase):
    def fixture(self,root):
        source,binding,member,expected,typed=fixture(root)
        fetch=source.fetch;source.close()
        binding.update(status='completed',task_id='synthetic',source_pins={'scan':'synthetic'})
        binding_raw=json.dumps(binding,indent=2).encode();(root/'binding.json').write_bytes(binding_raw)
        qualify(binding,binding_sha256=digest(canonical(binding)),expected_task_id='synthetic',
            expected_archive_sha256=binding['block_manifest']['sha256'],
            expected_scan_source_pins=binding['source_pins'],member_name=member,
            fetch=fetch,destination=root/'qualified',max_compact_bytes=4*1024**2)
        (root/'scratch').mkdir()
        return {'qualification_sha256':digest((root/'qualified/storage-qualification.json').read_bytes()),
            'binding_path':root/'binding.json','binding_file_sha256':digest(binding_raw),
            'scratch_parent':root/'scratch','max_scratch_bytes':8*1024**3}

    def test_independent_all_rows_and_witnesses_without_original_database(self):
        with tempfile.TemporaryDirectory(prefix='rbf-independent-virtual-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            result=verify(root/'qualified',**args)
            self.assertEqual(result['witnesses'],24)
            self.assertEqual(result['tables'],2)
            self.assertFalse(result['full_teacher_target_acceptance'])
            self.assertFalse(result['full_cohort_qualified'])
            self.assertEqual(list((root/'scratch').iterdir()),[])

    def test_corrupted_compressed_bytes_rejected_and_input_retained(self):
        with tempfile.TemporaryDirectory(prefix='rbf-independent-corrupt-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root);path=root/'qualified/compact.sqlite.gz'
            with path.open('ab') as out:out.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'compressed artifact SHA'):
                verify(root/'qualified',**args)
            self.assertTrue(path.exists())

    def test_typed_table_failure_retains_own_decoded_scratch(self):
        with tempfile.TemporaryDirectory(prefix='rbf-independent-table-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root);path=root/'qualified/storage-qualification.json'
            data=json.loads(path.read_bytes());data['compaction']['tables']['events']['sha256']='0'*64
            raw=json.dumps(data,indent=2).encode();path.write_bytes(raw);args['qualification_sha256']=digest(raw)
            with self.assertRaisesRegex(ValueError,'typed table differs'):
                verify(root/'qualified',**args)
            retained=list((root/'scratch').glob('rbf-one-database-*/state.sqlite'))
            self.assertEqual(len(retained),1)


if __name__=='__main__':unittest.main()
