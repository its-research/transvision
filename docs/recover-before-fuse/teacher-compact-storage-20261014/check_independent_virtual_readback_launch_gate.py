"""Exercise generated remote admission against actual small filesystem fixtures."""
import hashlib
import json
import os
from pathlib import Path
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import launch_independent_virtual_readback_ssh112 as launcher


class Controls(unittest.TestCase):
    def fixture(self, root):
        q=root/'producer/output/qualified';q.mkdir(parents=True)
        (q/'compact.sqlite.gz').write_bytes(b'synthetic-stored-bytes')
        proof={'encoding':{'stored_bytes':22,'decoded_bytes':4096}}
        return q,proof

    def seal(self,q,proof):
        raw=json.dumps(proof).encode();sha=hashlib.sha256(raw).hexdigest()
        (q/'storage-qualification.json').write_bytes(raw)
        (q.parents[1]/'supervisor-terminal.json').write_text('{"returncode":0}')
        (q.parent/'job-terminal.json').write_text(json.dumps({'status':'completed','storage_result_sha256':sha}))
        (q/'terminal.json').write_text(json.dumps({'status':'completed',
            'own_verified_compact_scratch_released':True,'storage_qualification_sha256':sha}))
        return sha

    def admit(self,q,sha,*,live=False):
        _,deploy=launcher.programs()
        gate=deploy[deploy.index('def bounded_metadata('):deploy.index('assert shutil.disk_usage')]
        original=Path.exists
        def exists(path):
            if str(path)=='/proc/949213':return live
            return original(path)
        with patch.object(Path,'exists',exists):
            exec(compile(gate,'generated_remote_producer_admission','exec'),
                 {'pathlib':pathlib,'json':json,'hashlib':hashlib,
                  'p':{'stored_root':str(q)},'contract':{'qualification_sha256':sha}})

    def test_complete_matching_producer_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            q,proof=self.fixture(Path(tmp).resolve());self.admit(q,self.seal(q,proof))

    def test_live_producer_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            q,proof=self.fixture(Path(tmp).resolve());sha=self.seal(q,proof)
            with self.assertRaisesRegex(AssertionError,'still active'):self.admit(q,sha,live=True)

    def test_invalid_stored_and_decoded_bounds_rejected(self):
        for key in ('stored_bytes','decoded_bytes'):
            for value in (0,-1,True,8*1024**3+1):
                with self.subTest(key=key,value=value),tempfile.TemporaryDirectory() as tmp:
                    q,proof=self.fixture(Path(tmp).resolve());proof['encoding'][key]=value
                    with self.assertRaises(AssertionError):self.admit(q,self.seal(q,proof))

    def test_byte_and_metadata_mismatch_rejected(self):
        for name in ('compact.sqlite.gz','storage-qualification.json'):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as tmp:
                q,proof=self.fixture(Path(tmp).resolve());sha=self.seal(q,proof)
                with (q/name).open('ab') as f:f.write(b'corruption')
                with self.assertRaises(AssertionError):self.admit(q,sha)

    def test_failed_producer_or_unreleased_scratch_rejected(self):
        for failure in ('supervisor','job','release','scratch'):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
                q,proof=self.fixture(Path(tmp).resolve());sha=self.seal(q,proof)
                if failure=='supervisor':(q.parents[1]/'supervisor-terminal.json').write_text('{"returncode":1}')
                elif failure=='job':(q.parent/'job-terminal.json').write_text('{"status":"failed"}')
                elif failure=='scratch':(q/'compact.sqlite').write_bytes(b'preserved')
                else:
                    t=json.loads((q/'terminal.json').read_text());t['own_verified_compact_scratch_released']=False
                    (q/'terminal.json').write_text(json.dumps(t))
                with self.assertRaises(AssertionError):self.admit(q,sha)

    def test_oversized_metadata_rejected_before_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            q,proof=self.fixture(Path(tmp).resolve());sha=self.seal(q,proof)
            with (q/'storage-qualification.json').open('wb') as f:f.truncate(1024**2+1)
            with self.assertRaisesRegex(AssertionError,'bounded'):self.admit(q,sha)

    def test_symlink_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            q,proof=self.fixture(Path(tmp).resolve());sha=self.seal(q,proof)
            path=q/'storage-qualification.json';raw=path.read_bytes();path.unlink()
            other=q/'other.json';other.write_bytes(raw);path.symlink_to(other)
            with self.assertRaisesRegex(AssertionError,'symlink'):self.admit(q,sha)


if __name__=='__main__':unittest.main()
