import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import conditional_container_wall_guard_candidate as guard


class Controls(unittest.TestCase):
    def run_case(self, allowed):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();out=root/'supervision';out.mkdir()
            extension={'authority':'112可以超过四小时，只要eta日志齐全','attempt_id':'synthetic',
                       'poll_seconds':1,'max_log_bytes':100000,'max_log_age_seconds':60}
            resources={'wall_seconds':1,'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0}
            raw=json.dumps({'resources':resources,'eta_extension':extension}).encode()
            (root/'contract.json').write_bytes(raw)
            policy={'kind':'rbf_conditional_ETA_wall_guard_candidate_v1','wall_seconds':1,'CPU':2,
                    'container_id':'a'*64,'container_name':'synthetic','container_PID':123,
                    'job_root':str(root),'contract_name':'contract.json',
                    'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resources',
                    'started_at':'1970-01-01T00:00:00+00:00','eta_extension':extension}
            policy_path=root/'policy.json';policy_path.write_text(json.dumps(policy))
            live={'State':{'Running':True}};dead={'State':{'Running':False}}
            inspections=[live,live,live,dead] if allowed else [live,live,live,live,dead]
            waits=[([],[],[]),([5],[],[])] if allowed else [([],[],[])]
            # No Docker command can run; all state/actions are explicit fakes.
            with patch.object(guard,'inspect',side_effect=inspections), \
                 patch.object(guard,'verify_identity') as verify, \
                 patch.object(guard,'stop') as stop, \
                 patch.object(guard.os,'pidfd_open',create=True,side_effect=lambda _:os.open('/dev/null',os.O_RDONLY)), \
                 patch.object(guard.select,'select',side_effect=waits), \
                 patch.object(guard.time,'time',return_value=100), \
                 patch.object(guard.GuardObserver,'observe',return_value={'extension_evidence_satisfied':allowed}):
                guard.run(policy_path,out)
                self.assertGreaterEqual(verify.call_count,3)
                if allowed:stop.assert_not_called()
                else:stop.assert_called_once_with('a'*64)
            terminal=json.loads((out/'terminal.json').read_text())
            return terminal

    def test_supported_eta_waits_beyond_original_deadline_until_process_exit(self):
        self.assertEqual(self.run_case(True)['action'],'original_process_exited_without_intervention')

    def test_missing_extension_evidence_enforces_owned_attempt_budget(self):
        self.assertEqual(self.run_case(False)['action'],'stopped_at_original_wall')


if __name__=='__main__':unittest.main()
