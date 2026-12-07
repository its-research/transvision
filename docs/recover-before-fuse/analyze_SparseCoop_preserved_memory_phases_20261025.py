"""Analyze immutable failed-run samples; RSS is never summed as physical usage."""
from pathlib import Path
import collections,datetime,hashlib,json,statistics
B=Path('/Volumes/Data/test/recover-before-fuse');R=B/'SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card/memory-diagnostic-candidate/registered-finalization-readback-20261024T233810'
p=R/'memory-watch.jsonl';rb=R/'readback.json';registration=json.loads(rb.read_text());spec=next(x for x in registration['artifacts'] if x['name']=='memory-watch');raw=p.read_bytes();assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256'];samples=[json.loads(x) for x in raw.splitlines()];assert len(samples)==167

def kv(text):
 out={}
 for line in text.splitlines():
  k,_,v=line.partition(':') if ':' in line else (line.split(maxsplit=1)+[''])[:2]+['']
  if ':' not in line:
   parts=line.split();
   if len(parts)==2:
    try:out[parts[0]]=int(parts[1])
    except ValueError:pass
   continue
  fields=v.split()
  if fields:
   try:out[k]=int(fields[0])*(1024 if len(fields)>1 and fields[1]=='kB' else 1)
   except ValueError:pass
 return out
rows=[]
for i,s in enumerate(samples):
 m=kv(s['meminfo']);ev=kv(s['memory_events']);parents=collections.Counter(x['ppid'] for x in s['descendants']);groups=[{'parent_pid':pid,'sampled_children':n,'parent_present_in_sample':any(x['pid']==pid for x in s['descendants'])} for pid,n in parents.most_common() if n>=8]
 rows.append({'index':i,'at':s['at'],'monotonic':s['monotonic'],'seconds_from_start':s['monotonic']-samples[0]['monotonic'],'descendant_count':len(s['descendants']),'large_parent_child_groups':groups,'MemAvailable_bytes':m['MemAvailable'],'host_AnonPages_bytes':m['AnonPages'],'host_Shmem_bytes':m['Shmem'],'host_Cached_bytes':m['Cached'],'host_SwapFree_bytes':m['SwapFree'],'cgroup_memory_current_bytes':int(s['memory_current']),'cgroup_swap_current_bytes':int(s['swap_current']),'cgroup_oom_kill':ev.get('oom_kill',0),'host_oom_kill':s['vmstat']['oom_kill'],'pressure_memory':s['pressure_memory']})
assert all(rows[i]['monotonic']<rows[i+1]['monotonic'] for i in range(len(rows)-1));first=rows[0];oom=next(x for x in rows if x['cgroup_oom_kill']>first['cgroup_oom_kill']);idx=oom['index'];peak=max(rows,key=lambda x:x['cgroup_memory_current_bytes']);largest=max(rows,key=lambda x:x['descendant_count']);minimum=min(rows,key=lambda x:x['MemAvailable_bytes']);gaps=[rows[i+1]['monotonic']-x['monotonic'] for i,x in enumerate(rows[:-1])]
summary={'at':datetime.datetime.now().astimezone().isoformat(),'task':registration['task'],'source_memory_watch':{'path':str(p),'sha256':spec['sha256'],'bytes':len(raw)},'registered_readback':{'path':str(rb),'sha256':hashlib.sha256(rb.read_bytes()).hexdigest()},'samples':len(rows),'sample_gap_seconds':{'median':statistics.median(gaps),'maximum':max(gaps)},'first_sample':first,'max_container_memory_sample':peak,'max_descendant_sample':largest,'minimum_host_available_sample':minimum,'first_observed_container_kill_increment_sample':oom,'previous_observation_before_kill':rows[idx-1] if idx else None,'first_kill_observation_window_seconds':gaps[idx-1] if idx else None,'terminal_counter_deltas':{'container_oom_kill':rows[-1]['cgroup_oom_kill']-first['cgroup_oom_kill'],'host_oom_kill':rows[-1]['host_oom_kill']-first['host_oom_kill']},'attribution_limits':['Process command/rank identities and PSS/private-dirty bytes were not sampled. Parent-child grouping is topology, not proof of DataLoader or model ownership.','RSS includes shared pages and cannot be summed as physical RAM. Host AnonPages/Shmem are host scope, not task-exclusive allocation.','Cgroup OOM-kill counter changes prove a cgroup kill occurred; recorded counters do not identify the killed PID or prove a specific allocator cause.','Killed execution does not establish the minimum sufficient RAM. Queue-capacity arithmetic is not measured resident memory.'],'repair_planning_implication':'Use a qualified larger-RAM nonoverlapping candidate, or establish allocator/layout parity while preserving the frozen RNG/worker/prefetch contract. Existing measurements cannot justify lowering workers/prefetch or silently readmitting the unchanged 64GB host.','additional_measurements_for_attribution':['cgroup memory.stat anon/file/shmem over the same phase','bounded smaps_rollup PSS/private-dirty per process with PID start identity and command/rank mapping','kernel victim evidence when permitted'],'scope':{'new_remote_execution':False,'new_retry_authorized':False,'training_configuration_changed':False,'teacher_modified':False,'full_training_admitted':False}}
out=B/'SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card/memory-diagnostic-candidate/preserved-memory-phase-attribution';out.mkdir(exist_ok=False);(out/'per-sample-summary.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));summary['sample_summary_sha256']=hashlib.sha256((out/'per-sample-summary.jsonl').read_bytes()).hexdigest();(out/'review.json').write_text(json.dumps(summary,indent=2)+'\n');(out/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps({'review':str(out/'review.json'),'sha256':hashlib.sha256((out/'review.json').read_bytes()).hexdigest(),'peak_memory_bytes':peak['cgroup_memory_current_bytes'],'peak_descendants':largest['descendant_count'],'large_groups_at_peak_descendants':largest['large_parent_child_groups'],'max_sampling_gap_seconds':max(gaps),'first_kill_window_seconds':summary['first_kill_observation_window_seconds'],'minimum_host_available_bytes':minimum['MemAvailable_bytes']}))
