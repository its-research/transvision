"""One approved target-only /proc+cgroup observation. No GPU/model/database calls."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,json,os,time
TARGET='18abed2123c14d63ac411ec7ea6ba611'
TARGET_SOURCE='711b05277b6b5f48e8a1358176a71678f89740a79ceecb34160cd1f7b9020262'
MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
ROOT='/clearml_agent_cache/teacher-jumps-once-'+TARGET
WORKERS={'10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7'}
IMAGE='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate_grant(a,source_SHA):
 assert a['approved'] is True and a['direct_human_reply_received'] is True
 assert a['scope']=='3090_current_teacher_host_CPU_cgroup_readonly_namespace_auxfix_once'
 assert a['probe_SHA']==source_SHA and a['target_task']==TARGET and a['target_source_SHA']==TARGET_SOURCE
 assert set(a['eligible_workers'])==WORKERS and a['execution_count']==1
 for k in ['host_PID_and_cgroup_namespaces_authorized','physical_overlap_exception_for_readonly_CPU_only','metadata_only','no_environment_reads','no_GPU_calls','preserve_current_tasks','code_to_ClearML_API_authorized','metadata_to_files_host_authorized']:
  assert a[k] is True
 assert a['automatic_retry'] is False and a['sample_seconds']==5

def target_identity(argv):
 for key in ['--manifest-sha256','--sequence','--output']:
  if argv.count(key)!=1:return None
 try:
  value=lambda key:argv[argv.index(key)+1]
  sid=value('--sequence');output=value('--output')
  scripts=[s for s in argv if s.endswith('/run_mixed_teacher_numeric.py')]
  if len(scripts)!=1 or not scripts[0].startswith(ROOT+'/'):return None
  if len(sid)!=4 or not sid.isdigit() or sid=='0087':return None
  if value('--manifest-sha256')!=MANIFEST or output!=ROOT+'/outputs/'+sid:return None
  return sid
 except (IndexError,ValueError):return None

def unified_group(text):
 rows=[line.split(':',2) for line in text.splitlines()]
 matches=[r[2] for r in rows if len(r)==3 and r[0]=='0' and r[1]=='']
 if len(matches)!=1:return None
 path=PurePosixPath(matches[0])
 if not path.is_absolute() or '..' in path.parts:return None
 return path

def ancestor_groups(group):
 assert isinstance(group,PurePosixPath) and group.is_absolute() and '..' not in group.parts
 return [group,*group.parents]

def namespace_identity():
 result=dict(same_cgroup_namespace_as_host_init=None,namespace_identity_read_errors=[])
 values={}
 for label,path in [('self','/proc/self/ns/cgroup'),('host_init','/proc/1/ns/cgroup')]:
  try:values[label]=os.readlink(path)
  except OSError as e:result['namespace_identity_read_errors'].append(dict(path=path,error=type(e).__name__))
 if len(values)==2:result['same_cgroup_namespace_as_host_init']=values['self']==values['host_init']
 result['observed_namespace_links']=values
 return result

def snapshot(pid):
 base=Path('/proc')/str(pid);threads={}
 for path in (base/'task').iterdir():
  try:
   row=(path/'stat').read_text().rsplit(')',1)[1].split();threads[path.name]=dict(state=row[0],CPU_ticks=int(row[11])+int(row[12]),start_ticks=int(row[19]))
  except FileNotFoundError:pass
 return dict(at=time.time(),start_ticks=threads[str(pid)]['start_ticks'],threads=threads,affinity_observed=sorted(os.sched_getaffinity(pid)))

def legacy_cpu_group(text):
 for line in text.splitlines():
  parts=line.split(':',2)
  if len(parts)==3 and 'cpu' in parts[1].split(','):
   path=PurePosixPath(parts[2])
   if path.is_absolute() and '..' not in path.parts:return path
 return None

def read_legacy_cpu(pid):
 result=dict(version=1,ancestor_visibility_complete=False,entries=[],memory_cgroup_admission_not_proven=True)
 try:
  group=legacy_cpu_group((Path('/proc')/str(pid)/'cgroup').read_text())
  if group is None:return dict(result,reason='cpu controller unavailable')
  mounts=[line.split() for line in Path('/proc/self/mountinfo').read_text().splitlines()]
  candidates=[x for x in mounts if '-' in x and x[x.index('-')+1]=='cgroup' and 'cpu' in x[x.index('-')+3].split(',')]
  if len(candidates)!=1:return dict(result,reason='unique CPU controller mount unavailable')
  mount=candidates[0];root=Path(mount[4]);assert root.is_relative_to('/sys/fs/cgroup')
  ns=namespace_identity();same=ns['same_cgroup_namespace_as_host_init'] is True
  result.update(ns);result.update(target_cgroup=str(group),cgroup_mount_exposes_host_root=mount[3]=='/')
  all_files=True
  for parent in ancestor_groups(group):
   folder=root/str(parent).lstrip('/');assert folder.resolve().is_relative_to(root.resolve())
   entry=dict(path=str(parent),files={})
   for name in ['cpu.cfs_quota_us','cpu.cfs_period_us','cpu.stat','cpuacct.usage']:
    try:entry['files'][name]=(folder/name).read_text()
    except (OSError,PermissionError) as e:entry['files'][name]=dict(unavailable=type(e).__name__)
   all_files=all_files and all(isinstance(entry['files'][key],str) for key in ['cpu.cfs_quota_us','cpu.cfs_period_us'])
   result['entries'].append(entry)
  result['ancestor_walk_to_mount_root_complete']=mount[3]=='/' and all_files
  result['ancestor_visibility_complete']=result['ancestor_walk_to_mount_root_complete'] and same
 except (OSError,PermissionError,ValueError,AssertionError,IndexError) as e:result['observation_error']=type(e).__name__
 return result

def read_cgroup(pid):
 result=dict(version=2,ancestor_visibility_complete=False,entries=[])
 try:
  group=unified_group((Path('/proc')/str(pid)/'cgroup').read_text())
  if group is None:return read_legacy_cpu(pid)
  result['target_cgroup']=str(group)
  result.update(namespace_identity())
  mounts=[x.split() for x in Path('/proc/self/mountinfo').read_text().splitlines()]
  root_mount=any(x[3]=='/' and x[4]=='/sys/fs/cgroup' and x[x.index('-')+1]=='cgroup2' for x in mounts)
  result['cgroup_mount_exposes_host_root']=root_mount
  root=Path('/sys/fs/cgroup');all_nonroot_cpu=True
  for parent in ancestor_groups(group):
   folder=root/str(parent).lstrip('/');entry=dict(path=str(parent),files={})
   assert folder.resolve().is_relative_to(root.resolve())
   for name in ['cpu.max','cpu.stat','memory.max','memory.current','memory.events','cpuset.cpus.effective']:
    f=folder/name
    try:entry['files'][name]=f.read_text()
    except (FileNotFoundError,PermissionError,OSError) as e:entry['files'][name]=dict(unavailable=type(e).__name__)
   if parent!=PurePosixPath('/') and not isinstance(entry['files']['cpu.max'],str):all_nonroot_cpu=False
   result['entries'].append(entry)
  result['ancestor_walk_to_mount_root_complete']=root_mount and all_nonroot_cpu
  result['ancestor_visibility_complete']=result['ancestor_walk_to_mount_root_complete'] and result['same_cgroup_namespace_as_host_init'] is True
  result['root_cpu_max_absence_is_not_a_numeric_quota_measurement']=True
 except (OSError,PermissionError,ValueError,AssertionError) as e:result['observation_error']=type(e).__name__
 return result

def collect():
 found={};scan_errors=0
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   # Inspect command line only to match the frozen task; never retain unrelated commands.
   argv=[x.decode('utf-8','replace') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
   sid=target_identity(argv)
   if sid is not None:found[int(p.name)]=sid
  except (OSError,PermissionError):scan_errors+=1
 assert len(found)<=16,'Unexpected matching process population'
 before={};groups={}
 for pid in found:
  try:before[pid]=snapshot(pid);groups[pid]=read_cgroup(pid)
  except (OSError,KeyError):pass
 mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
 sample_started=time.monotonic();time.sleep(5);result=[];hz=os.sysconf('SC_CLK_TCK')
 for pid,a in before.items():
  row=dict(PID=pid,sequence=found[pid],before=a,cgroup=groups[pid])
  try:
   b=snapshot(pid);assert a['start_ticks']==b['start_ticks'];deltas=[]
   for tid,t in b['threads'].items():
    if tid in a['threads'] and t['start_ticks']==a['threads'][tid]['start_ticks']:
     deltas.append(dict(TID=int(tid),state=t['state'],CPU_delta_seconds=(t['CPU_ticks']-a['threads'][tid]['CPU_ticks'])/hz))
   row.update(after=b,threads=deltas,CPU_delta_seconds=sum(t['CPU_delta_seconds'] for t in deltas),same_process_identity=True)
  except (OSError,KeyError,AssertionError):row['process_ended_or_identity_changed_during_observation']=True
  result.append(row)
 return dict(at=datetime.datetime.now().astimezone().isoformat(),target_task=TARGET,matched_processes=len(found),processes=result,sample_wall_seconds=time.monotonic()-sample_started,host_MemAvailable=mem['MemAvailable'],unrelated_commands_retained=False,unrelated_environments_read=False,unrelated_process_read_errors_count=scan_errors,numeric_work=False,GPU_calls=False,signals_sent=False,resource_limits_set=False,actual_runtime_speedup_proven=False)

def main():
 from clearml import Task
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 current cgroup CPU read-only probe once',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,auto_resource_monitoring=False,output_uri='http://10.100.34.118:8081')
 params=task.get_parameters();raw=params['General/authorization_json'];assert hashlib.sha256(raw.encode()).hexdigest()==params['General/authorization_SHA'];auth=json.loads(raw);validate_grant(auth,sha(__file__))
 assert os.environ['CLEARML_WORKER_ID'] in WORKERS
 task.reload();assert task.data.to_dict()['container']['image']==IMAGE
 target=Task.get_task(task_id=TARGET);target.reload();assert str(target.status)=='in_progress' and hashlib.sha256(target.data.script.diff.encode()).hexdigest()==TARGET_SOURCE
 assert target.data.to_dict()['last_worker']=='10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
 result=collect();result.update(probe_task=task.id,worker=os.environ['CLEARML_WORKER_ID'],probe_SHA=sha(__file__),authorization_SHA=hashlib.sha256(raw.encode()).hexdigest(),automatic_retry=False)
 path=Path.cwd()/'current-teacher-CPU-readonly-observation.json'
 with path.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 task.upload_artifact('current-teacher-CPU-readonly-observation',artifact_object=path,wait_on_upload=True)
 print(json.dumps(dict(report_SHA=sha(path),target_processes=result['matched_processes'],numeric_work=False,signals_sent=False)))
 task.close()
if __name__=='__main__':main()
