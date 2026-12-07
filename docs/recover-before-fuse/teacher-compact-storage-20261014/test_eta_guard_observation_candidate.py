from pathlib import Path
import tempfile
import unittest
from durable_eta_log_candidate import DurableETALog
from eta_guard_observation_candidate import GuardObserver
from storage_stage_eta_candidate import StageETA


class Controls(unittest.TestCase):
    def test_restart_retains_head_and_rejects_producer_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();path=root/'eta.jsonl'
            writer=DurableETALog(path,attempt_id='one',max_bytes=100000)
            self.addCleanup(writer.close)
            t=[0];stage=StageETA('SHA',total=100,unit='bytes',clock=lambda:t[0],wall_clock=lambda:1000+t[0])
            writer.emit(stage.report());prefix=path.read_bytes();t[0]=10;writer.emit(stage.report(10))
            def observer():return GuardObserver(root/'guard',attempt_id='one',max_log_bytes=100000,max_log_age_seconds=60)
            first=observer();self.assertTrue(first.observe(path,now=1011)['extension_evidence_satisfied'])
            resumed=observer();self.assertEqual(resumed.head,first.head)
            path.write_bytes(prefix)
            self.assertFalse(resumed.observe(path,now=1012)['extension_evidence_satisfied'])
            self.assertEqual(observer().head,first.head)

    def test_missing_data_is_not_process_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            obs=GuardObserver(root/'guard',attempt_id='one',max_log_bytes=100000,max_log_age_seconds=60)
            result=obs.observe(root/'missing',now=1000)
            self.assertEqual(result['reason'],'log_readback_failed')
            self.assertFalse(result['runtime_action_taken'])

    def test_checkpoint_corruption_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();directory=root/'guard'
            obs=GuardObserver(directory,attempt_id='one',max_log_bytes=100000,max_log_age_seconds=60)
            obs.observe(root/'missing',now=1000)
            path=directory/'00000001.json';path.write_bytes(path.read_bytes().replace(b'"one"',b'"two"'))
            with self.assertRaises(ValueError):
                GuardObserver(directory,attempt_id='one',max_log_bytes=100000,max_log_age_seconds=60)


if __name__=='__main__':unittest.main()
