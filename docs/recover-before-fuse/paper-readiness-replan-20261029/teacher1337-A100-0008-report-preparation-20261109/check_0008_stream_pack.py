"""Synthetic-only Linux packing controls; never use real payloads."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import pack_0008_stream_once as receiver


class PackingControls(unittest.TestCase):
    def setUp(self):
        if sys.platform != 'linux':
            raise RuntimeError('Linux only; never execute on Mac')
        self.temp = tempfile.TemporaryDirectory(prefix='rbf0008-pack-synthetic-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'manifest.json'
        self.output = self.root / 'attempt'
        self.payloads = [b'', b'a', b'b' * 511, b'c' * 512, b'd' * 513] + [b'test'] * 14
        self.files = [dict(name='sample/file-' + str(i), bytes=len(b),
                           sha256=hashlib.sha256(b).hexdigest()) for i, b in enumerate(self.payloads)]
        self.wire = b''.join(self.payloads)

    def run_receiver(self, wire=None, files=None, free=10**12):
        files = self.files if files is None else files
        raw = json.dumps(dict(sequence='0008', seed=1337, files=files)).encode()
        self.manifest.write_bytes(raw)
        pins = dict(MANIFEST=self.manifest, MANIFEST_SHA=hashlib.sha256(raw).hexdigest(),
                    TOTAL=sum(x['bytes'] for x in files), OUTPUT_PARENT=self.root)
        stdin = types.SimpleNamespace(buffer=io.BytesIO(self.wire if wire is None else wire))
        with patch.multiple(receiver, **pins), patch.object(receiver.sys, 'stdin', stdin), \
                patch.object(receiver.shutil, 'disk_usage', return_value=types.SimpleNamespace(free=free)):
            receiver.main(self.output)

    def test_complete_archive_and_members(self):
        self.run_receiver()
        proof = json.loads((self.output / 'complete.json').read_bytes())
        self.assertEqual(proof['saved_members_full_SHA'], 20)
        self.assertEqual(len(proof['verified_original_files']), 19)
        self.assertTrue(proof['exact_input_EOF'])
        self.assertFalse(proof['scientific_execution'])
        self.assertFalse(proof['published'])
        self.assertFalse((self.output / 'sample').exists())

    def test_truncated_retains_failure(self):
        with self.assertRaises(ValueError): self.run_receiver(self.wire[:-1])
        self.assertTrue((self.output / 'failure.json').is_file())
        self.assertTrue((self.output / 'sequence0008-original-payload.tar').is_file())
        self.assertFalse((self.output / 'complete.json').exists())

    def test_trailing_retains_failure(self):
        with self.assertRaises(ValueError): self.run_receiver(self.wire + b'x')
        self.assertTrue((self.output / 'failure.json').is_file())
        self.assertFalse((self.output / 'complete.json').exists())

    def test_wrong_sha(self):
        with self.assertRaises(ValueError): self.run_receiver(b'x' + self.wire[1:])
        self.assertTrue((self.output / 'failure.json').is_file())

    def test_space_rejected_before_attempt(self):
        with self.assertRaises(ValueError): self.run_receiver(free=receiver.RESERVE)
        self.assertFalse(self.output.exists())

    def test_existing_attempt_not_overwritten(self):
        self.output.mkdir(); marker = self.output / 'keep'; marker.write_bytes(b'original')
        with self.assertRaises(ValueError): self.run_receiver()
        self.assertEqual(marker.read_bytes(), b'original')

    def test_duplicate_member(self):
        self.files[1]['name'] = self.files[0]['name']
        with self.assertRaises(ValueError): self.run_receiver()
        self.assertFalse(self.output.exists())

    def test_unsafe_path(self):
        for name in ['../escape', '/absolute', 'a/../b', 'a\\b', 'a//b']:
            with self.subTest(name=name):
                self.files[0]['name'] = name
                with self.assertRaises(ValueError): self.run_receiver()
                self.assertFalse(self.output.exists())

    def test_missing_member(self):
        with self.assertRaises(ValueError): self.run_receiver(files=self.files[:-1])
        self.assertFalse(self.output.exists())

    def test_output_symlink(self):
        target = self.root / 'target'; target.mkdir(); self.output.symlink_to(target)
        with self.assertRaises(ValueError): self.run_receiver()
        self.assertEqual(list(target.iterdir()), [])

    def test_bool_size_rejected(self):
        self.files[0]['bytes'] = False
        with self.assertRaises(ValueError): self.run_receiver()
        self.assertFalse(self.output.exists())

    def test_manifest_name_collision(self):
        self.files[0]['name'] = 'candidate-stage-manifest.json'
        with self.assertRaises(ValueError): self.run_receiver()
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
