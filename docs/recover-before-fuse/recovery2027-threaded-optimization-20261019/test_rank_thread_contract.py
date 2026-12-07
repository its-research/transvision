import unittest
from unittest.mock import patch
from rank_thread_contract import validate_rank_cpu_map, apply_rank_cpu_map

class CPUContractTests(unittest.TestCase):
    def test_valid_explicit_disjoint_assignment(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        self.assertEqual(validate_rank_cpu_map(groups,allowed_cpus=range(32),quota_cores=16),tuple(map(tuple,groups)))
    def test_rejects_overlap_affinity_and_quota(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        cases=[([groups[0],groups[0],*groups[2:]],range(32),16),
               (groups,range(15),16),(groups,range(32),0),
               (groups,range(32),float('nan')),
               ([[0,0,1,2],*groups[1:]],range(32),16)]
        for g,a,q in cases:
            with self.subTest(groups=g,quota=q),self.assertRaises(ValueError):
                validate_rank_cpu_map(g,allowed_cpus=a,quota_cores=q)

    def test_each_rank_enforces_only_its_admitted_mask(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        for rank in range(4):
            with self.subTest(rank=rank), patch('rank_thread_contract.os.sched_getaffinity',
                    side_effect=[set(range(16)),set(groups[rank])],create=True), \
                    patch('rank_thread_contract.os.sched_setaffinity',create=True) as setter:
                receipt=apply_rank_cpu_map(rank,groups,quota_cores=16)
                setter.assert_called_once_with(0,tuple(groups[rank]))
                self.assertEqual(receipt['CPU_affinity'],groups[rank])
                self.assertFalse(receipt['host_resource_ownership_verified'])

    def test_invalid_reservation_never_changes_affinity(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        with patch('rank_thread_contract.os.sched_getaffinity',return_value=set(range(16)),create=True), \
                patch('rank_thread_contract.os.sched_setaffinity',create=True) as setter:
            with self.assertRaises(ValueError):
                apply_rank_cpu_map(0,groups,quota_cores=-1)
            setter.assert_not_called()

    def test_failed_kernel_readback_is_not_accepted(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        with patch('rank_thread_contract.os.sched_getaffinity',return_value=set(range(16)),create=True), \
                patch('rank_thread_contract.os.sched_setaffinity',create=True):
            with self.assertRaises(RuntimeError):
                apply_rank_cpu_map(0,groups,quota_cores=16)

    def test_thread_count_is_selected_not_fixed_at_four(self):
        for count in (1,2,8,24):
            groups=[list(range(i*count,(i+1)*count)) for i in range(4)]
            self.assertEqual(validate_rank_cpu_map(groups,allowed_cpus=range(104),
                quota_cores=None,threads_per_rank=count),tuple(map(tuple,groups)))

    def test_observed_quota_is_reported_without_fixed_admission_floor(self):
        groups=[list(range(i,i+4)) for i in (0,4,8,12)]
        with patch('rank_thread_contract.os.sched_getaffinity',
                side_effect=[set(range(16)),set(groups[0])],create=True), \
                patch('rank_thread_contract.os.sched_setaffinity',create=True):
            receipt=apply_rank_cpu_map(0,groups,quota_cores=8)
            self.assertTrue(receipt['selected_threads_exceed_observed_quota'])
            self.assertFalse(receipt['quota_modified'])

if __name__=='__main__':unittest.main()
