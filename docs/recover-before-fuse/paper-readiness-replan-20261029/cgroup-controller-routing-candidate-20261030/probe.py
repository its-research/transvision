"""Offline cgroup CPU routing candidate. No remote calls or resource mutations."""
import re
from pathlib import PurePosixPath as P

def absolute(value):
    p=P(value)
    if not p.is_absolute() or '..' in p.parts: raise ValueError('unsafe absolute path')
    return p

def unescape(value):
    return re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),value)

def parse_groups(text):
    rows=[]
    for line in text.splitlines():
        parts=line.split(':',2)
        if len(parts)!=3: raise ValueError('malformed cgroup row')
        rows.append(dict(hierarchy=parts[0],controllers=parts[1].split(',') if parts[1] else [],group=absolute(parts[2])))
    return rows

def parse_mounts(text):
    rows=[]
    for line in text.splitlines():
        fields=line.split(); split=fields.index('-')
        if split<6 or len(fields)<split+4: raise ValueError('malformed mountinfo')
        fs=fields[split+1]
        if fs not in ('cgroup','cgroup2'):continue
        rows.append(dict(fs=fs,root=absolute(unescape(fields[3])),mount=absolute(unescape(fields[4])),controllers=fields[split+3].split(',')))
    return rows

def cpu_route(cgroups,mountinfo):
    """Prefer explicit v1 CPU controller in hybrid layouts; preserve ambiguity."""
    groups=parse_groups(cgroups); mounts=parse_mounts(mountinfo)
    legacy=[g for g in groups if 'cpu' in g['controllers']]
    if legacy:
        selected=legacy; candidates=[m for m in mounts if m['fs']=='cgroup' and 'cpu' in m['controllers']];version=1
    else:
        selected=[g for g in groups if g['hierarchy']=='0' and not g['controllers']]
        candidates=[m for m in mounts if m['fs']=='cgroup2'];version=2
    if len(selected)!=1:return dict(available=False,reason='missing_or_ambiguous_CPU_group')
    group=selected[0]['group']
    candidates=[m for m in candidates if group.is_relative_to(m['root'])]
    if len(candidates)!=1:return dict(available=False,reason='missing_or_ambiguous_CPU_mount',group=str(group))
    mount=candidates[0]; entries=[];current=group
    while True:
        entries.append(dict(group=str(current),folder=str(mount['mount']/current.relative_to(mount['root']))))
        if current==mount['root']:break
        current=current.parent
    return dict(available=True,version=version,group=str(group),mount_root=str(mount['root']),mount_point=str(mount['mount']),host_root_exposed=mount['root']==P('/'),entries=entries)

def observe_cpu(route,read_text,namespace_same):
    """Use an injected bounded reader; absent/denied/malformed values stay unknown."""
    result=dict(route=route,entries=[],effective_quota_cores=None,quota_chain_proven=False,namespace_same=namespace_same)
    if not route['available']:return result
    values=[];known=True
    for entry in route['entries']:
        row=dict(entry,files={});folder=P(entry['folder'])
        names=['cpu.max'] if route['version']==2 else ['cpu.cfs_quota_us','cpu.cfs_period_us']
        for name in names:
            try:row['files'][name]=read_text(str(folder/name))
            except OSError as exc:row['files'][name]=dict(unavailable=type(exc).__name__);known=False
        try:
            if route['version']==2:
                q,period=row['files']['cpu.max'].split();period=int(period)
                if period<=0:raise ValueError('invalid period')
                quota=None if q=='max' else int(q)
                if quota is not None and quota<=0:raise ValueError('invalid quota')
            else:
                quota=int(row['files']['cpu.cfs_quota_us']);period=int(row['files']['cpu.cfs_period_us'])
                if quota < -1 or quota==0 or period<=0:raise ValueError('invalid quota')
                if quota==-1:quota=None
            row['quota_cores']=None if quota is None else quota/period
            if quota is not None:values.append(quota/period)
        except (ValueError,TypeError,AttributeError):known=False;row['parsed_quota_unknown']=True
        result['entries'].append(row)
    result['quota_chain_proven']=known and route['host_root_exposed'] and namespace_same is True
    if result['quota_chain_proven']:
        result['effective_quota_cores']=min(values) if values else None
        result['explicitly_unlimited_complete_chain']=not values
    return result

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
 assert a['scope']=='3090_current_teacher_host_CPU_controller_mount_routing_readonly_once'
 assert a['probe_SHA']==source_SHA and a['target_task']==TARGET and a['target_source_SHA']==TARGET_SOURCE
 assert set(a['eligible_workers'])==WORKERS and a['execution_count']==1
 for k in ['host_PID_and_cgroup_namespaces_authorized','physical_overlap_exception_for_readonly_CPU_only','metadata_only','no_environment_reads','no_GPU_calls','preserve_current_tasks','code_to_ClearML_API_authorized','metadata_to_files_host_authorized']:
  assert a[k] is True
 assert a['automatic_retry'] is False and a['sample_seconds']==5
 assert a['filtered_cgroup_mount_metadata_read_authorized'] is True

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

def read_cgroup(pid):
 result=dict(ancestor_visibility_complete=False,quota_chain_proven=False,effective_quota_cores=None)
 try:
  groups=(Path('/proc')/str(pid)/'cgroup').read_text()
  mounts=Path('/proc/self/mountinfo').read_text()
  route=cpu_route(groups,mounts);ns=namespace_identity()
  result=observe_cpu(route,lambda path:Path(path).read_text(),ns['same_cgroup_namespace_as_host_init'])
  result.update(ns)
  result['target_controller_groups']=[dict(hierarchy=g['hierarchy'],controllers=g['controllers'],group=str(g['group'])) for g in parse_groups(groups)]
  result['filtered_cgroup_mounts']=[dict(m,root=str(m['root']),mount=str(m['mount'])) for m in parse_mounts(mounts)]
  result['ancestor_visibility_complete']=result['quota_chain_proven']
 except (OSError,ValueError,IndexError) as exc:result['observation_error']=type(exc).__name__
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
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher3407 CPU controller mount routing read-only once',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,auto_resource_monitoring=False,output_uri='http://10.100.34.118:8081')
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
