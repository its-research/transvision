"""Local entry failure controls; not Linux or real artifact qualification."""
import hashlib
import json
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch
import original_forest_rank_job_v2_candidate as job

class EntryControls(unittest.TestCase):
    def test_complete_pins_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); pins={}
            for name in job.REQUIRED_SOURCES:
                (root/name).write_bytes(name.encode())
                pins[name]=hashlib.sha256(name.encode()).hexdigest()
            job.verify_sources(root,pins)
            (root/'dispatch-binding.json').write_text('changed')
            with self.assertRaises(ValueError): job.verify_sources(root,pins)

    def test_missing_required_pin_rejected(self):
        with self.assertRaises(ValueError): job.verify_sources(Path('/unused'),{})

    def test_traversal_rejected_before_read(self):
        pins={name:'0'*64 for name in job.REQUIRED_SOURCES}
        pins={'../escape':'0'*64,**pins}
        with patch.object(job,'sha',side_effect=AssertionError('must not read')):
            with self.assertRaises(ValueError): job.verify_sources(Path('/unused'),pins)

    def test_preflight_and_stream_errors_write_redacted_terminal(self):
        for error in (AssertionError('secret-token-url'),OSError('secret-token-url'),KeyboardInterrupt('secret-token-url')):
            with self.subTest(error=type(error).__name__),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);scratch=root/'rank0-scratch';scratch.mkdir();(scratch/'partial').write_bytes(b'preserve')
                with patch.object(job,'run',side_effect=error):
                    try: job.main(root)
                    except RuntimeError: rendered=traceback.format_exc()
                    else: self.fail('failure expected')
                record=json.loads((root/'terminal.json').read_text())
                self.assertEqual(record['status'],'failed')
                self.assertEqual(record['error_type'],type(error).__name__)
                self.assertNotIn('secret-token-url',rendered+(root/'terminal.json').read_text())
                self.assertEqual((scratch/'partial').read_bytes(),b'preserve')

    def test_success_and_existing_terminal_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(job,'run',return_value={'status':'completed','scientific_acceptance':False}) as run:
                job.main(root); original=(root/'terminal.json').read_bytes()
                with self.assertRaises(FileExistsError): job.main(root)
            self.assertEqual(run.call_count,1)
            self.assertEqual((root/'terminal.json').read_bytes(),original)

    def test_redirect_rejected(self):
        with self.assertRaises(ValueError):
            job.NoRedirect().redirect_request(None,None,302,'',{},'http://untrusted/')

if __name__=='__main__': unittest.main(verbosity=2)
