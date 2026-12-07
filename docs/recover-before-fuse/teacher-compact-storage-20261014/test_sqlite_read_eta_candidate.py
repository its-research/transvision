import unittest
from sqlite_read_eta_candidate import ReadStage
from conditional_eta_extension_candidate import assess

class Pages:
    def read_at(self,offset,length):return b'x'*length

class Controls(unittest.TestCase):
    def test_repeated_reads_count_as_activity_not_completion_percent(self):
        pages=Pages();logs=[]
        with ReadStage(pages,'integrity',logs.append):
            self.assertEqual(pages.read_at(0,10),b'x'*10)
            pages.read_at(0,10)
        self.assertEqual(logs[-1]['completed'],20)
        self.assertIsNone(logs[-1]['total'])
        self.assertIsNone(logs[-1]['eta_seconds'])
        self.assertNotIn('read_at',pages.__dict__)

    def test_exception_restores_page_reader_and_reports_failure(self):
        pages=Pages();logs=[]
        with self.assertRaisesRegex(ValueError,'failure'):
            with ReadStage(pages,'integrity',logs.append):raise ValueError('failure')
        self.assertNotIn('read_at',pages.__dict__)
        self.assertEqual(logs[-1]['outcome'],'failed')

    def test_explicit_unknown_permission_does_not_allow_missing_or_stale_logs(self):
        pages=Pages();logs=[]
        with ReadStage(pages,'integrity',logs.append):
            now=logs[0]['observed_at']
            self.assertTrue(assess(logs,now=now,max_log_age_seconds=60,allow_unknown_eta=True)['extension_evidence_satisfied'])
            self.assertFalse(assess(logs,now=now+61,max_log_age_seconds=60,allow_unknown_eta=True)['extension_evidence_satisfied'])
            self.assertFalse(assess([],now=now,max_log_age_seconds=60,allow_unknown_eta=True)['extension_evidence_satisfied'])

if __name__=='__main__':unittest.main()
