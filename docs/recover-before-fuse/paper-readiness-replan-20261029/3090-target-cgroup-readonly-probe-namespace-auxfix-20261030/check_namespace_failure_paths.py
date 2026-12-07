"""Fake filesystem permission cases only; no real /proc/cgroup observation."""
from pathlib import Path,PurePosixPath
from unittest.mock import patch
import importlib.util,json,hashlib,datetime,ast
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'3090-target-cgroup-readonly-probe-preparation-20261030'
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
new=load('auxfix_probe_control',HERE/'probe.py');old=load('prior_probe_control',OLD/'probe.py');checks=[]
def fixture(version,missing_leaf=False,cropped=False):
 root='/sys/fs/cgroup' if version==2 else '/sys/fs/cgroup/cpu,cpuacct'
 data={'/proc/42/cgroup':'0::/docker/test\n' if version==2 else '2:cpu,cpuacct:/docker/test\n'}
 data['/proc/self/mountinfo']='42 41 0:29 '+('/cropped' if cropped else '/')+' '+root+' ro - '+('cgroup2 cgroup rw' if version==2 else 'cgroup cgroup rw,cpu,cpuacct')+'\n'
 for rel in ['/docker/test','/docker','']:
  if version==2:
   files={'cpu.max':'800000 100000\n' if rel=='/docker/test' else 'max 100000\n','cpu.stat':'usage_usec 17\n','memory.max':'max\n','memory.current':'1024\n','memory.events':'oom 0\n','cpuset.cpus.effective':'0-111\n'}
   if not rel:files.pop('cpu.max')
   if missing_leaf and rel=='/docker/test':files.pop('cpu.max')
  else:
   files={'cpu.cfs_quota_us':'800000\n' if rel=='/docker/test' else '-1\n','cpu.cfs_period_us':'100000\n','cpu.stat':'nr_throttled 0\n','cpuacct.usage':'17\n'}
   if missing_leaf and rel=='/docker/test':files.pop('cpu.cfs_quota_us')
  data.update({root+rel+'/'+k:v for k,v in files.items()})
 return data

def run(module,version,*,denied=None,missing_leaf=False,cropped=False):
 data=fixture(version,missing_leaf,cropped);reads=[]
 class FakePath:
  def __init__(self,*args):self.p=PurePosixPath(*args)
  def __truediv__(self,x):return FakePath(self.p/x)
  def __str__(self):return str(self.p)
  def resolve(self):return self.p
  def is_relative_to(self,x):return self.p.is_relative_to(x)
  def read_text(self):
   key=str(self.p);reads.append(key)
   if key not in data:raise FileNotFoundError(key)
   return data[key]
 def links(path):
  if path==denied:raise PermissionError('synthetic namespace identity permission denial')
  return 'cgroup:[123]'
 with patch.object(module,'Path',FakePath),patch.object(module.os,'readlink',side_effect=links):r=module.read_cgroup(42)
 return r,reads
for version in [1,2]:
 before,reads=run(old,version,denied='/proc/1/ns/cgroup');assert not before['entries'] and before['observation_error']=='PermissionError';checks.append('v'+str(version)+' prior premature-return defect reproduced synthetically')
 for denied in ['/proc/1/ns/cgroup','/proc/self/ns/cgroup']:
  r,reads=run(new,version,denied=denied);assert len(r['entries'])==3 and r['ancestor_walk_to_mount_root_complete'] is True
  assert r['ancestor_visibility_complete'] is False and r['same_cgroup_namespace_as_host_init'] is None
  assert r['namespace_identity_read_errors'][0]['path']==denied
  key='cpu.max' if version==2 else 'cpu.cfs_quota_us';assert r['entries'][0]['files'][key].startswith('800000')
  checks.append('v'+str(version)+' '+denied+' denied: quota reads continue; identity remains unproven')
 r,reads=run(new,version);assert r['ancestor_visibility_complete'] is True and len(r['entries'])==3;checks.append('v'+str(version)+' normal identity and complete ancestor walk retained')
 r,reads=run(new,version,missing_leaf=True);assert r['ancestor_visibility_complete'] is False and r['ancestor_walk_to_mount_root_complete'] is False;checks.append('v'+str(version)+' missing leaf quota is not treated as unlimited')
 r,reads=run(new,version,cropped=True);assert r['ancestor_visibility_complete'] is False;checks.append('v'+str(version)+' cropped mount is not treated as host-root proof')
def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef)}
a,b=functions(OLD/'probe.py'),functions(HERE/'probe.py');changed=[n for n in a if a[n]!=b[n]];assert set(changed)=={'validate_grant','read_legacy_cpu','read_cgroup'}
assert set(b)-set(a)=={'namespace_identity'};checks.append('only grant scope and auxiliary identity/read-path functions changed; collect snapshot target matcher main unchanged')
old_dispatch=(OLD/'dispatch_once.py').read_text();new_dispatch=(HERE/'dispatch_once.py').read_text();assert old_dispatch.replace("NAME='teacher3407-current-target-cgroup-readonly-once-20261030'","NAME='teacher3407-current-target-cgroup-readonly-namespace-auxfix-once-20261030'")==new_dispatch
assert 'SYS_PTRACE' not in new_dispatch and '--privileged' not in new_dispatch;checks.append('dispatcher changes only unique Task name; no capability escalation')
report=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,controlled_permission_denial_only=True,real_proc_or_cgroup_reads=False,remote_calls=False,numeric_oracles_called=False,extra_privileges_added=False,namespace_identity_not_invented=True,changed_original_probe_functions=changed,source_SHA=hashlib.sha256((HERE/'probe.py').read_bytes()).hexdigest(),checker_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with (HERE/'namespace-permission-fault-controls.json').open('x') as f:json.dump(report,f,indent=2);f.write('\n')
print(json.dumps(report))
