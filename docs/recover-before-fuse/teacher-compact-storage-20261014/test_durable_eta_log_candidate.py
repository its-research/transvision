from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import durable_eta_log_candidate as log
from conditional_eta_extension_candidate import assess
from storage_stage_eta_candidate import StageETA


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name).resolve()/'eta.jsonl'
        self.writer=log.DurableETALog(self.path,attempt_id='attempt1',max_bytes=1024**2)
        self.addCleanup(self.writer.close)

    def read(self, **kwargs):
        return log.read_verified(self.path,attempt_id='attempt1',max_bytes=1024**2,**kwargs)

    def test_concurrent_writes_are_complete_and_chained(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.writer.emit, ({'n':i} for i in range(40))))
        rows,head=self.read()
        self.assertEqual(head['sequence'],40)
        self.assertEqual({r['n'] for r in rows},set(range(40)))

    def test_attempt_tamper_and_partial_record_rejected(self):
        self.writer.emit({'n':1});raw=self.path.read_bytes()
        for bad in (raw.replace(b'attempt1',b'attempt2'), raw.replace(b'"n":1',b'"n":2'),raw[:-1]):
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError): self.read()

    def test_valid_prefix_rollback_detected_against_reader_head(self):
        self.writer.emit({'n':1});prefix=self.path.read_bytes()
        _,prior=self.read()
        self.writer.emit({'n':2});_,latest=self.read(previous_head=prior)
        self.path.write_bytes(prefix)
        with self.assertRaisesRegex(ValueError,'rolled back'):self.read(previous_head=latest)

    def test_existing_log_not_overwritten_and_cap_failure_latches(self):
        with self.assertRaises(FileExistsError):
            log.DurableETALog(self.path,attempt_id='attempt1',max_bytes=100)
        self.writer.max_bytes=10
        with self.assertRaisesRegex(ValueError,'byte cap'):self.writer.emit({'n':1})
        with self.assertRaises(RuntimeError):self.writer.emit({})
        self.assertEqual(self.path.read_bytes(),b'')

    def test_fsync_failure_never_acknowledges_record(self):
        with patch.object(log.os,'fsync',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):self.writer.emit({'n':1})
        self.assertEqual(self.writer.sequence,0)
        with self.assertRaises(RuntimeError):self.writer.emit({'n':2})

    def test_verified_real_eta_records_feed_extension_assessment(self):
        t=[0]
        stage=StageETA('SHA',total=100,unit='bytes',clock=lambda:t[0],wall_clock=lambda:1000+t[0])
        self.writer.emit(stage.report());t[0]=10;self.writer.emit(stage.report(10))
        records,_=self.read()
        self.assertTrue(assess(records,now=1011,max_log_age_seconds=60)['extension_evidence_satisfied'])


if __name__=='__main__':unittest.main()
