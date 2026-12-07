"""Execute exact generated job suffix on synthetic archive; no production admission claim."""
import hashlib,json,time
from pathlib import Path
import tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
from eta_storage_programs_candidate import programs
from check_compact_verified_pages_candidate import fixture
from range_sqlite_candidate import canonical,digest
from durable_eta_log_candidate import DurableETALog,read_verified
from run_virtual_teacher_storage_eta_candidate import qualify

class Controls(unittest.TestCase):
    def execute(self,root,fail_logging=False):
        source,binding,member,_,_=fixture(root);fetch=source.fetch;source.close()
        binding.update(status='completed',task_id='synthetic',source_pins={'scanner':'synthetic'})
        raw=json.dumps(binding).encode();(root/'binding.json').write_bytes(raw)
        out=root/'output';out.mkdir();cg=root/'cgroup';cg.mkdir()
        for n in ('memory.current','memory.peak'):(cg/n).write_text('20000000')
        extension={'max_log_bytes':1048576}
        c={'binding_file_sha256':digest(raw),'binding_canonical_sha256':digest(canonical(binding)),
           'archive_bytes':binding['block_manifest']['bytes'] if 'bytes' in binding['block_manifest'] else 0,
           'archive_sha256':binding['block_manifest']['sha256'],'task_id':'synthetic',
           'expected_scan_source_pins':binding['source_pins'],'member_name':member,'attempt_id':'synthetic-job'}
        scope=dict(root=root,out=out,cg=cg,c=c,extension=extension,json=json,time=time,
                   sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(),digest=digest,canonical=canonical,
                   p={'url':'synthetic','token':'test-token'},qualify=qualify,DurableETALog=DurableETALog,
                   http_range_fetcher=lambda *a,**kw:fetch)
        source='binding_raw='+programs()[0].split('binding_raw=',1)[1]
        # Fixture-only disk admission mock; real host capacity is not qualified.
        with patch('shutil.disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
            if fail_logging:
                with patch.object(DurableETALog,'emit',side_effect=OSError('synthetic sink failure')):
                    with self.assertRaises(OSError):exec(compile(source,'exact_job_suffix','exec'),scope)
            else:exec(compile(source,'exact_job_suffix','exec'),scope)
        return out

    def test_exact_suffix_retains_durable_ETA_and_success_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.execute(Path(tmp).resolve())
            terminal=json.loads((out/'job-terminal.json').read_text())
            self.assertEqual(terminal['status'],'completed')
            self.assertEqual(terminal['storage_result_sha256'],digest((out/'qualified/storage-qualification.json').read_bytes()))
            records,_=read_verified(out/'eta.jsonl',attempt_id='synthetic-job',max_bytes=1048576)
            self.assertGreater(len(records),20)
            self.assertFalse(terminal['scientific_acceptance'])

    def test_exact_suffix_log_failure_records_failure_without_storage_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.execute(Path(tmp).resolve(),True)
            self.assertEqual(json.loads((out/'job-terminal.json').read_text())['status'],'failed')
            self.assertFalse((out/'qualified/storage-qualification.json').exists())

if __name__=='__main__':unittest.main()
