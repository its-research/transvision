"""Exact payload, bounded eviction, oversized rows and failure retention."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zlib

from check_virtual_teacher_storage_qualification import Controls as StorageControls
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools/event_track_v2x'))
from compact_teacher_cached_reader_candidate import open_compressed,open_existing


class Controls(unittest.TestCase):
    def fixture(self,root):
        result=StorageControls().run_case(root)
        (root/'scratch').mkdir()
        encoding=result['encoding']
        return {'path':root/'qualified/compact.sqlite.gz',
            'stored_sha256':encoding['stored_sha256'],'decoded_sha256':encoding['decoded_sha256'],
            'decoded_bytes':encoding['decoded_bytes'],'scratch_parent':root/'scratch',
            'max_scratch_bytes':4*1024**2,'min_free_bytes':8*1024**3}

    def test_full_payload_rows_match_frozen_adapter_and_hot_queries_reuse_exact_bytes(self):
        with tempfile.TemporaryDirectory(prefix='rbf-cached-reader-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            import compact_teacher_reader as baseline
            with baseline.open_compressed(**args) as db:
                expected=list(db.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha'))
            with open_compressed(**args,max_cache_bytes=8192,max_cache_entries=4) as db:
                key=expected[0][0]
                for _ in range(5):
                    self.assertEqual(db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0],expected[0][2])
                info=db.rbf_witness_cache_info()
                self.assertEqual(info['misses'],1);self.assertEqual(info['hits'],4)
                self.assertEqual(list(db.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha')),expected)
                self.assertLessEqual(db.rbf_witness_cache_info()['peak_payload_bytes'],8192)
                self.assertLessEqual(db.rbf_witness_cache_info()['entries'],4)
            self.assertEqual(db.rbf_witness_cache_info()['payload_bytes'],0)
            self.assertEqual(list((root/'scratch').iterdir()),[])

    def test_oversize_payload_is_returned_exactly_without_caching(self):
        with tempfile.TemporaryDirectory(prefix='rbf-cache-oversize-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            with open_compressed(**args,max_cache_bytes=1,max_cache_entries=1) as db:
                key=db.execute('SELECT sha FROM main.priority_probe_witnesses LIMIT 1').fetchone()[0]
                values=[db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0] for _ in range(2)]
                self.assertEqual(values[0],values[1])
                self.assertGreater(len(zlib.decompress(values[0])),0)
                info=db.rbf_witness_cache_info();self.assertEqual(info['misses'],2)
                self.assertEqual(info['hits'],0);self.assertEqual(info['payload_bytes'],0)

    def test_lru_eviction_redecodes_exact_bytes_within_entry_bound(self):
        with tempfile.TemporaryDirectory(prefix='rbf-cache-eviction-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            with open_compressed(**args,max_cache_bytes=8192,max_cache_entries=2) as db:
                keys=[r[0] for r in db.execute('SELECT sha FROM main.priority_probe_witnesses ORDER BY sha LIMIT 3')]
                def get(key):
                    return db.execute('SELECT payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()[0]
                first=get(keys[0]);get(keys[1]);self.assertEqual(get(keys[0]),first)
                get(keys[2]);before=db.rbf_witness_cache_info()
                get(keys[1]);after=db.rbf_witness_cache_info()
                self.assertEqual(before['entries'],2)
                self.assertEqual(after['misses'],before['misses']+1)
                self.assertEqual(after['entries'],2)
                self.assertLessEqual(after['peak_payload_bytes'],8192)
                self.assertEqual(get(keys[0]),first)

    def test_consumer_failure_keeps_original_failure_scratch(self):
        with tempfile.TemporaryDirectory(prefix='rbf-cache-failure-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            with self.assertRaisesRegex(ValueError,'synthetic consumer failure'):
                with open_compressed(**args) as db:
                    db.execute('SELECT payload FROM priority_probe_witnesses LIMIT 1').fetchone()
                    raise ValueError('synthetic consumer failure')
            self.assertEqual(len(list((root/'scratch').glob('rbf-one-database-*/state.sqlite'))),1)
            self.assertEqual(db.rbf_witness_cache_info()['payload_bytes'],0)

    def test_invalid_cache_parameters_rejected_before_touching_input(self):
        with self.assertRaisesRegex(ValueError,'bounded payload cache'):
            with open_compressed('/no-input',max_cache_bytes=float('inf')):pass

    def test_existing_database_full_SHA_gate_and_failure_preserve_original(self):
        import gzip,hashlib
        with tempfile.TemporaryDirectory(prefix='rbf-existing-cache-') as tmp:
            root=Path(tmp).resolve();args=self.fixture(root)
            existing=root/'retained.sqlite';existing.write_bytes(gzip.decompress(args['path'].read_bytes()))
            before=existing.read_bytes();sha=hashlib.sha256(before).hexdigest()
            with self.assertRaisesRegex(ValueError,'physical compact SHA'):
                with open_existing(existing,'0'*64):pass
            with self.assertRaisesRegex(RuntimeError,'diagnostic consumer failed'):
                with open_existing(existing,sha,max_cache_bytes=8192,max_cache_entries=4) as db:
                    expected=list(db.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha'))
                    self.assertEqual(list(db.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha')),expected)
                    raise RuntimeError('diagnostic consumer failed')
            self.assertEqual(existing.read_bytes(),before)
            self.assertEqual(db.rbf_witness_cache_info()['payload_bytes'],0)


if __name__=='__main__':unittest.main()
