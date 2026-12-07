import unittest
from unittest.mock import Mock
from conditional_container_supervisor_candidate import wait_for_conditional_container

class Controls(unittest.TestCase):
    def test_observation_timeouts_do_not_become_deadlines(self):
        protector=Mock();protector.poll.return_value=None
        wait=Mock(side_effect=[([],[],[]),([],[],[]),([9],[],[])])
        self.assertEqual(wait_for_conditional_container(9,protector,wait=wait),'container_exited')
        self.assertEqual(wait.call_count,3)

    def test_dead_guard_live_process_requires_attention(self):
        protector=Mock();protector.poll.return_value=1
        wait=Mock(return_value=([],[],[]))
        with self.assertRaisesRegex(RuntimeError,'still live'):
            wait_for_conditional_container(9,protector,wait=wait)

    def test_guard_exit_race_rechecks_original_process(self):
        protector=Mock();protector.poll.return_value=0
        wait=Mock(side_effect=[([],[],[]),([9],[],[])])
        self.assertEqual(wait_for_conditional_container(9,protector,wait=wait),'container_exited')

if __name__=='__main__':unittest.main()
