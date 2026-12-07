from pathlib import Path
import hashlib
import io
import tempfile
import unittest
from unittest.mock import patch
import seal_storage_eta_candidate as candidate
from compact_verified_pages_release_hook_candidate import original


class SealControls(unittest.TestCase):
    def test_corrupt_decoded_bytes_fail_full_readback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();src=root/'source';src.write_bytes(b'input')
            logs=[]
            with patch.object(candidate.gzip,'open',return_value=io.BytesIO(b'wrong')):
                with self.assertRaisesRegex(ValueError,'full-byte readback'):
                    candidate.seal_compressed(src,root/'out',hashlib.sha256(b'input').hexdigest(),
                        max_output_bytes=1000,min_free_bytes=0,progress=logs.append)
            self.assertEqual(logs[-1]['stage'],'seal_gzip_full_readback')
            self.assertEqual(logs[-1]['outcome'],'failed')
            self.assertTrue(src.exists())
            self.assertTrue((root/'out').exists())

    def test_exact_gzip_bytes_and_receipt_match_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve(); src = root/'source'
            src.write_bytes(bytes(range(256))*9000)
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            before = original.seal_compressed(src,root/'before.gz',sha,
                max_output_bytes=4*1024**2,min_free_bytes=0)
            logs = []
            after = candidate.seal_compressed(src,root/'after.gz',sha,
                max_output_bytes=4*1024**2,min_free_bytes=0,progress=logs.append)
            self.assertEqual(before,after)
            self.assertEqual((root/'before.gz').read_bytes(),(root/'after.gz').read_bytes())
            done = [r for r in logs if r['outcome']=='completed']
            self.assertEqual(len(done),5)
            self.assertTrue(all(r['completed']==r['total'] and r['eta_seconds']==0 for r in done))
            self.assertTrue(src.exists())

    def test_wrong_source_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();src=root/'source';src.write_bytes(b'input')
            with self.assertRaisesRegex(ValueError,'source SHA'):
                candidate.seal_compressed(src,root/'out','wrong',max_output_bytes=100,min_free_bytes=0)
            self.assertFalse((root/'out').exists())

    def test_byte_cap_preserves_partial_output_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();src=root/'source';src.write_bytes(b'input')
            logs=[]
            with self.assertRaisesRegex(ValueError,'byte cap'):
                candidate.seal_compressed(src,root/'out',hashlib.sha256(b'input').hexdigest(),
                    max_output_bytes=1,min_free_bytes=0,progress=logs.append)
            self.assertTrue(src.exists())
            self.assertTrue((root/'out').exists())
            self.assertEqual(logs[-1]['outcome'],'failed')


if __name__ == '__main__':
    unittest.main()
