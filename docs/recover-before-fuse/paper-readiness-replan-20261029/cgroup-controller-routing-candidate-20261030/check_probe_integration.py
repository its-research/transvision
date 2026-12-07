from pathlib import Path
import importlib.util,unittest
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('new_probe',Path(__file__).with_name('probe.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Fake:
 values={};reads=[]
 def __init__(self,p):self.p=str(p)
 def __truediv__(self,p):return Fake(self.p+'/'+str(p))
 def read_text(self):
  Fake.reads.append(self.p)
  if self.p not in self.values:raise FileNotFoundError(self.p)
  return self.values[self.p]
class Controls(unittest.TestCase):
 def setUp(self):
  Fake.reads=[];Fake.values={'/proc/7/cgroup':'0::/docker/a','/proc/self/mountinfo':'1 0 0:1 / /sys/fs/cgroup/unified rw - cgroup2 cgroup rw'}
 def observe(self,same=None):
  with patch.object(m,'Path',Fake),patch.object(m,'namespace_identity',return_value=dict(same_cgroup_namespace_as_host_init=same,namespace_identity_read_errors=[dict(error='PermissionError')] if same is None else [])):
   return m.read_cgroup(7)
 def test_aux_permission_does_not_skip_actual_paths(self):
  r=self.observe();self.assertIn('/sys/fs/cgroup/unified/docker/a/cpu.max',Fake.reads);self.assertFalse(r['quota_chain_proven'])
 def test_actual_unified_mount_reads_and_parent_cap(self):
  for p,q in [('docker/a','800000 100000'),('docker','400000 100000'),('','max 100000')]:Fake.values['/sys/fs/cgroup/unified'+('/'+p if p else '')+'/cpu.max']=q
  r=self.observe(True);self.assertEqual(r['effective_quota_cores'],4);self.assertTrue(r['quota_chain_proven'])
 def test_hybrid_routes_to_v1(self):
  Fake.values['/proc/7/cgroup']+='\n3:cpu,cpuacct:/docker/b';Fake.values['/proc/self/mountinfo']+='\n2 0 0:2 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct';r=self.observe();self.assertEqual(r['route']['version'],1);self.assertIn('/sys/fs/cgroup/cpu/docker/b/cpu.cfs_quota_us',Fake.reads)
 def test_retained_mounts_are_filtered(self):
  Fake.values['/proc/self/mountinfo']+='\n3 0 0:3 / /unrelated rw - ext4 disk rw';r=self.observe();self.assertEqual(len(r['filtered_cgroup_mounts']),1);self.assertNotIn('/unrelated',str(r))
 def test_missing_mount_never_guesses_sysfs_root(self):
  Fake.values['/proc/self/mountinfo']='1 0 0:3 / /other rw - ext4 disk rw';r=self.observe(True);self.assertFalse(r['quota_chain_proven']);self.assertFalse(any(p.endswith('cpu.max') for p in Fake.reads))
if __name__=='__main__':unittest.main()
