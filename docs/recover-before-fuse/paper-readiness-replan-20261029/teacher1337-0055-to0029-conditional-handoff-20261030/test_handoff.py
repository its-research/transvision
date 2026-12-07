import unittest,copy
from check_handoff import validate
class Controls(unittest.TestCase):
 def setUp(self):
  self.proof=dict(sequence='0055',seed=1337,events=199,factor_rows=3123,actual_container_exit_code=0,actual_SSH_exit_code=0,contract_SHA='pinned',semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],automatic_retry=False,full46_accepted=False)
  for key in ['all_small_outputs_and_source_SHA_read_back','source_gzip_full_SHA_reread_on112','registered_original_archive_size_SHA_refreshed','all7_original_source_members_current_SHA_reread','original_six_numeric_oracles_passed','source_preserved']:self.proof[key]=True
  self.obs=dict(container_identity=dict(Id='original'),state=dict(Status='exited',Running=False,ExitCode=0))
  self.grant=dict(approved=True,direct_human_reply_received=True,question_item_id='call_a8ee1e123bc04b9eaa8a6d2108c4eee1/0',sequence='0029',events=178,factor_rows=3351,stage_count=1,source_preflight_count=1,execution_count=1,predecessor0055_terminal_and_complete_preservation_required=True,predecessor0055_container_id='original',predecessor0055_contract_SHA='pinned')
  self.report=dict(unchanged_six_oracles_complete=True,sequence_id='0055',seed=1337,contract_sha256='pinned')
 def call(self):return validate(self.proof,self.obs,self.grant,self.report,'pinned')
 def test_complete_requires_fresh_resources(self):self.assertFalse(self.call()['stage_permitted_without_fresh_resources'])
 def test_running_cannot_handoff(self):
  self.obs['state'].update(Status='running',Running=True)
  with self.assertRaises(AssertionError):self.call()
 def test_failed_cannot_handoff(self):
  self.obs['state']['ExitCode']=1
  with self.assertRaises(AssertionError):self.call()
 def test_other_container_rejected(self):
  self.obs['container_identity']['Id']='replacement'
  with self.assertRaises(AssertionError):self.call()
 def test_missing_source_SHA_rejected(self):
  self.proof['all7_original_source_members_current_SHA_reread']=False
  with self.assertRaises(AssertionError):self.call()
 def test_partial_oracles_rejected(self):
  self.proof['original_six_numeric_oracles_passed']=False
  with self.assertRaises(AssertionError):self.call()
 def test_changed_tolerance_rejected(self):
  self.proof['semantic_ATOL_RTOL']=[1e-7,1e-7]
  with self.assertRaises(AssertionError):self.call()
 def test_other_human_approval_rejected(self):
  self.grant['question_item_id']='other'
  with self.assertRaises(AssertionError):self.call()
 def test_duplicate_execution_rejected(self):
  self.grant['execution_count']=2
  with self.assertRaises(AssertionError):self.call()
 def test_wrong_report_contract_rejected(self):
  self.report['contract_sha256']='other'
  with self.assertRaises(AssertionError):self.call()
if __name__=='__main__':unittest.main()
