"""Finite transport controls; these do not qualify teacher numerical results."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
from clearml_stream_transport import read_rank


def archive_bytes(members):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w:gz') as archive:
        for name, content, kind in members:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.linkname = '/tmp/escape'
            member.size = len(content) if kind == tarfile.REGTYPE else 0
            archive.addfile(member, io.BytesIO(content) if member.isfile() else None)
    return out.getvalue()


class Response:
    def __init__(self, data, status=200):
        self.raw = io.BytesIO(data)
        self.status_code = status
        self.headers = {}
    def __enter__(self): return self
    def __exit__(self, *args): self.raw.close()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data = archive_bytes([('rank-0/file', b'evidence\x00' * 4096, tarfile.REGTYPE)])
        self.artifact = SimpleNamespace(url='http://10.100.34.118:8081/file', size=len(self.data),
                                       hash=hashlib.sha256(self.data).hexdigest())
        self.task = SimpleNamespace(artifacts={'replay-rank0': self.artifact})
        session = ModuleType('clearml.backend_api.session')
        session.Session = lambda: SimpleNamespace(token='test-token')
        self.requests = ModuleType('requests')
        self.requests.get = lambda *a, **k: Response(self.data)
        self.modules = patch.dict(sys.modules, {'requests':self.requests,
                    'clearml.backend_api.session':session})
        self.modules.start()
    def tearDown(self):
        self.modules.stop(); self.tmp.cleanup()
    def run_read(self):
        return read_rank(self.task, 'replay-rank0', self.root/'output',
                         max_unpacked_bytes=100000, max_members=10)
    def test_valid_promotes_only_after_full_hash(self):
        result = self.run_read()
        self.assertEqual(result['sha256'], self.artifact.hash)
        self.assertEqual((self.root/'output/rank-0/file').read_bytes(), b'evidence\x00'*4096)
        proof = json.loads((self.root/'output/archive-byte-binding.json').read_text())
        self.assertFalse(proof['scientific_acceptance'])
        self.assertFalse((self.root/'output.partial').exists())
        self.assertFalse(list(self.root.rglob('*.tar.gz')))
    def test_bad_hash_preserves_quarantine_without_binding(self):
        self.artifact.hash = '0'*64
        with self.assertRaises(ValueError): self.run_read()
        self.assertFalse((self.root/'output').exists())
        self.assertTrue((self.root/'output.partial/rank-0/file').exists())
        self.assertFalse((self.root/'output.partial/archive-byte-binding.json').exists())
    def test_existing_partial_prevents_network(self):
        (self.root/'output.partial').mkdir()
        self.requests.get = lambda *a, **k: self.fail('network called')
        with self.assertRaises(FileExistsError): self.run_read()
    def test_redirect_not_followed(self):
        def get(url, **kw):
            self.assertFalse(kw['allow_redirects'])
            self.assertEqual(url,self.artifact.url)
            return Response(b'',302)
        self.requests.get = get
        with self.assertRaises(ValueError): self.run_read()
        self.assertFalse((self.root/'output').exists())
    def test_duplicate_or_link_rejected(self):
        for members in [[('x',b'a',tarfile.REGTYPE),('x',b'b',tarfile.REGTYPE)],
                        [('x',b'',tarfile.SYMTYPE)], [('x',b'',tarfile.LNKTYPE)],
                        [('../x',b'a',tarfile.REGTYPE)]]:
            with self.subTest(members=members), tempfile.TemporaryDirectory() as folder:
                old=self.root; self.root=Path(folder)
                self.data=archive_bytes(members)
                self.artifact.size=len(self.data); self.artifact.hash=hashlib.sha256(self.data).hexdigest()
                with self.assertRaises(ValueError): self.run_read()
                self.assertFalse((self.root/'output').exists())
                self.root=old

if __name__ == '__main__': unittest.main()
