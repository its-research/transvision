import unittest
from routing import cpu_route,observe_cpu
V2='1 0 0:1 / /sys/fs/cgroup/unified rw - cgroup2 cgroup rw\n'
V1='2 0 0:2 / /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n'
class Controls(unittest.TestCase):
 def test_actual_v2_mount(self):
  r=cpu_route('0::/docker/abc',V2);self.assertEqual(r['entries'][0]['folder'],'/sys/fs/cgroup/unified/docker/abc')
 def test_hybrid_v1_CPU_preferred(self):
  r=cpu_route('0::/docker/a\n3:cpu,cpuacct:/docker/b',V2+V1);self.assertEqual(r['version'],1);self.assertEqual(r['group'],'/docker/b')
 def test_v2_subtree_mapping(self):
  r=cpu_route('0::/docker/a/child',V2.replace('/ /sys','/docker/a /sys'));self.assertEqual(r['entries'][0]['folder'],'/sys/fs/cgroup/unified/child');self.assertFalse(r['host_root_exposed'])
 def test_unreachable_group(self):self.assertFalse(cpu_route('0::/other',V2.replace('/ /sys','/docker/a /sys'))['available'])
 def test_ambiguous_mount(self):self.assertFalse(cpu_route('0::/a',V2+V2)['available'])
 def test_missing_CPU_controller(self):self.assertFalse(cpu_route('3:memory:/a',V1)['available'])
 def test_malformed(self):
  with self.assertRaises(ValueError):cpu_route('bad',V2)
 def test_traversal_rejected(self):
  with self.assertRaises(ValueError):cpu_route('0::/a/../b',V2)
 def test_mount_escaping(self):self.assertEqual(cpu_route('0::/a',V2.replace('unified','unified\\040space'))['mount_point'],'/sys/fs/cgroup/unified space')
 def test_ancestor_minimum(self):
  r=cpu_route('0::/a/b',V2);values=['800000 100000','400000 100000','max 100000'];f=dict(zip([e['folder']+'/cpu.max' for e in r['entries']],values));a=observe_cpu(r,f.__getitem__,True);self.assertTrue(a['quota_chain_proven']);self.assertEqual(a['effective_quota_cores'],4)
 def test_namespace_unknown(self):
  a=observe_cpu(cpu_route('0::/a',V2),lambda _: 'max 100000',None);self.assertFalse(a['quota_chain_proven']);self.assertNotIn('explicitly_unlimited_complete_chain',a)
 def test_permission_failure(self):
  def denied(_):raise PermissionError()
  self.assertFalse(observe_cpu(cpu_route('0::/a',V2),denied,True)['quota_chain_proven'])
 def test_missing_file(self):
  def missing(_):raise FileNotFoundError()
  self.assertFalse(observe_cpu(cpu_route('0::/a',V2),missing,True)['quota_chain_proven'])
 def test_malformed_quota(self):self.assertFalse(observe_cpu(cpu_route('0::/a',V2),lambda _:'0 100000',True)['quota_chain_proven'])
 def test_v1_finite(self):
  a=observe_cpu(cpu_route('3:cpu:/a',V1),lambda p:'200000' if 'quota' in p else '100000',True);self.assertEqual(a['effective_quota_cores'],2)
 def test_explicit_unlimited(self):self.assertTrue(observe_cpu(cpu_route('0::/a',V2),lambda _:'max 100000',True)['explicitly_unlimited_complete_chain'])
 def test_cropped_root_never_admitted(self):
  a=observe_cpu(cpu_route('0::/a/b',V2.replace('/ /sys','/a /sys')),lambda _:'max 100000',True);self.assertFalse(a['quota_chain_proven'])
if __name__=='__main__':unittest.main()
