import json
import pathlib
import tempfile
import unittest
from profile_replay_call import profile_call


class ProfileCallTests(unittest.TestCase):
    def test_one_call_same_result_and_visible_profile(self):
        calls=[]
        sentinel=object()
        def actual_step():
            calls.append(1)
            return sentinel
        with tempfile.TemporaryDirectory() as directory:
            output=pathlib.Path(directory)/'profile.json'
            result=profile_call(actual_step,output=output,event_id='e',event_index=53,arm='baseline')
            self.assertIs(result,sentinel)
            self.assertEqual(calls,[1])
            report=json.loads(output.read_text())
            self.assertEqual(report['outcome'],'returned')
            self.assertTrue(any(row['function']=='actual_step' for row in report['functions']))
            with self.assertRaises(FileExistsError):
                profile_call(actual_step,output=output,event_id='e',event_index=53,arm='baseline')
            self.assertEqual(calls,[1])

    def test_original_failure_propagates_and_is_recorded(self):
        error=RuntimeError('original failure')
        def actual_step():
            raise error
        with tempfile.TemporaryDirectory() as directory:
            output=pathlib.Path(directory)/'profile.json'
            with self.assertRaises(RuntimeError) as caught:
                profile_call(actual_step,output=output,event_id='e',event_index=53,arm='baseline')
            self.assertIs(caught.exception,error)
            report=json.loads(output.read_text())
            self.assertEqual(report['exception_type'],'RuntimeError')
            self.assertFalse(report['scientific_acceptance'])


if __name__=='__main__':unittest.main()
