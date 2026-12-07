import copy
import unittest
from storage_stage_eta_candidate import StageETA
from conditional_eta_extension_candidate import assess


class Controls(unittest.TestCase):
    def stream(self, total=100):
        clock=[0]
        stage=StageETA('full_SHA', total=total, unit='bytes' if total is not None else None,
                       clock=lambda:clock[0],wall_clock=lambda:1000+clock[0])
        logs=[stage.report()]
        clock[0]=10
        logs.append(stage.report(10))
        return logs

    def check(self, logs, now=1011):
        return assess(logs,now=now,max_log_age_seconds=60)

    def test_real_stage_records_allow_only_supported_extension(self):
        r=self.check(self.stream())
        self.assertTrue(r['extension_evidence_satisfied'])
        self.assertFalse(r['runtime_action_taken'])

    def test_unknown_and_transport_only_are_not_evidence(self):
        self.assertFalse(self.check(self.stream(None))['extension_evidence_satisfied'])
        self.assertEqual(self.check([{'stage':'range_transport_activity','bytes':999}])['reason'],
                         'incomplete_ETA_record')

    def test_stale_or_future_log_rejected(self):
        self.assertEqual(self.check(self.stream(),1100)['reason'],'stale_ETA_log')
        self.assertEqual(self.check(self.stream(),1005)['reason'],'future_or_regressed_timestamp')

    def test_counter_scope_and_eta_tampering_rejected(self):
        logs=self.stream()
        for key,value in [('completed',-1),('total',1),('eta_seconds',1),
                          ('recent_rate_per_second',float('nan')),('unit','rows')]:
            altered=copy.deepcopy(logs);altered[-1][key]=value
            self.assertFalse(self.check(altered)['extension_evidence_satisfied'],key)

    def test_missing_begin_and_failed_stage_rejected(self):
        logs=self.stream()
        self.assertEqual(self.check(logs[1:])['reason'],'missing_stage_begin')
        logs[-1]['outcome']='failed'
        self.assertEqual(self.check(logs)['reason'],'stage_failed')

    def test_fresh_heartbeat_does_not_refresh_actual_progress(self):
        logs=self.stream();last=copy.deepcopy(logs[-1])
        last.update(observed_at=1080,elapsed_seconds=80,seconds_since_actual_progress=70)
        logs.append(last)
        self.assertEqual(self.check(logs,1081)['reason'],'actual_progress_stale')

    def test_stage_completed_does_not_prove_job_completed(self):
        logs=self.stream();last=copy.deepcopy(logs[-1])
        last.update(observed_at=1020,elapsed_seconds=20,completed=100,eta_seconds=0,outcome='completed')
        logs.append(last)
        self.assertEqual(self.check(logs,1021)['reason'],
                         'no_active_stage_completion_requires_terminal_check')


if __name__=='__main__':unittest.main()
