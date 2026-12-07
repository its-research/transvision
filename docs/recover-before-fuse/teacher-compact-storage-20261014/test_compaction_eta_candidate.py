"""Real SQLite/codec parity; transport and disk admission are explicitly mocked."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sqlite3
import tempfile
import unittest
import zlib
import compact_verified_pages_eta_candidate as candidate
import compact_verified_pages_release_hook_candidate as baseline


class CompactionControls(unittest.TestCase):
    def test_rows_witnesses_and_output_bytes_match_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root/'source.sqlite'
            db = sqlite3.connect(source)
            db.executescript('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER NOT NULL,payload BLOB NOT NULL);'
                             'CREATE TABLE events(id INTEGER PRIMARY KEY,payload BLOB);')
            for i in range(3):
                raw = candidate.codec.canonical({'id':i,'rows':list(range(70))})
                db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',
                           (candidate.digest(raw),len(raw),zlib.compress(raw)))
                db.execute('INSERT INTO events VALUES(?,?)',(i,b'original\x00'))
            db.commit(); db.close()
            sha = candidate.sha_file(source)
            manifest = {'fixture':True}
            compressed = object.__new__(candidate.VerifiedRangeFile)
            compressed.manifest = manifest
            compressed.cache = {}
            compressed.cache_bytes = 0
            self.addCleanup(compressed.close)
            pages = SimpleNamespace(offset=0,size=source.stat().st_size,
                gzip=SimpleNamespace(fileobj=lambda:compressed))
            def verify(expected):
                actual = candidate.sha_file(source)
                if actual != expected:
                    raise ValueError('fixture source differs')
                return actual
            pages.verify_sha256 = verify
            pages.read_at = lambda offset,length: source.read_bytes()[offset:offset+length]
            binding = {'kind':'original_gzip_tar_range_binding_candidate_v1',
                       'files':[{'name':'fixture','offset':0,'bytes':pages.size,'sha256':sha}],
                       'block_manifest':manifest,
                       'block_manifest_sha256':candidate.digest(candidate.canonical(manifest))}
            @contextmanager
            def connection(_):
                src = sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)
                try: yield src
                finally: src.close()
            results = []
            logs = []
            for module,name in [(baseline,'before'),(candidate,'after')]:
                with patch.object(module,'readonly_sqlite',connection), patch.object(
                        module.shutil,'disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
                    results.append(module.compact_pages(pages,root/name,binding,
                        binding_sha256=candidate.digest(candidate.canonical(binding)),
                        member_name='fixture',max_output_bytes=1024**2,
                        progress=logs.append if module is candidate else lambda r:None))
            for key in ['output_sha256','output_bytes','witnesses','tables','all_witness_raw_bytes_equal']:
                self.assertEqual(results[0][key],results[1][key])
            terminals = {r['stage']:r for r in logs if r.get('outcome')=='completed'}
            for stage in ['source_table_digest:events', 'compact_table_digest:events',
                          'compact_schema_finalize', 'compact_SQLite_integrity',
                          'witness_payload_size_scan']:
                self.assertIn(stage, terminals)
                self.assertIsNone(terminals[stage]['total'])
                self.assertIsNone(terminals[stage]['eta_seconds'])
            self.assertEqual(terminals['compact_output_SHA']['completed'], results[1]['output_bytes'])
            for stage in ['compact_witnesses','copy_table:events','final_witness_readback']:
                self.assertEqual(terminals[stage]['completed'],3)
                self.assertEqual(terminals[stage]['total'],3)
                self.assertEqual(terminals[stage]['eta_seconds'],0)


if __name__ == '__main__':
    unittest.main()
