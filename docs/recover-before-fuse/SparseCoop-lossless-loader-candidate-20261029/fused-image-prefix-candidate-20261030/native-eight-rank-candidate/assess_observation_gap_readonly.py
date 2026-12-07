"""Interpret saved observations only. No probe, stop/restart or failure inference."""
from pathlib import Path
import datetime,hashlib,json
P=Path(__file__).resolve().parent
PLATFORM=P/'bounded-platform-stage-20261030T191743.json';HEARTBEAT=P/'worker-heartbeat-resource-gap-20261030T191835.json';STATS=P/'worker-runtime-stats-20261030T191812.json'
def ref(p):
 b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
t=json.loads(PLATFORM.read_bytes());h=json.loads(HEARTBEAT.read_bytes());stats=json.loads(STATS.read_bytes());observed=datetime.datetime.fromisoformat(h['at'])
assert t['task_id']==stats['task_id']=='bee9ce794b6a409da94e810ea7c5529c' and t['status']=='in_progress'
workers=[]
for w in h['workers']:
 stamp=datetime.datetime.fromisoformat(w['last_activity_time'].replace('Z','+00:00'));workers.append(dict(id=w['id'],last_actual_heartbeat=stamp.isoformat(),age_seconds=(observed-stamp).total_seconds(),task=w.get('task')))
assert len(workers)==3 and all(w['age_seconds']>180 for w in workers)
records=[]
for msg in t['lines']:
 for line in msg.splitlines():
  try:x=json.loads(line)
  except ValueError:continue
  if isinstance(x,dict):records.append(x)
batches=[x for x in records if x.get('phase')=='native_complete_batch_transport_verified'];assert {x['rank'] for x in batches}==set(range(8))
latest=max(batches,key=lambda x:x['at_epoch']);m=latest['memory'];mi={x.split(':')[0]:int(x.split()[1])*1024 for x in m['host_meminfo']};event=dict(x.split() for x in m['memory.events'].splitlines())
last=dict(at=datetime.datetime.fromtimestamp(latest['at_epoch'],datetime.timezone.utc).astimezone().isoformat(),host_MemAvailable_bytes=mi['MemAvailable'],host_SwapFree_bytes=mi['SwapFree'],task_cgroup_memory_current_bytes=int(m['memory.current']),task_cgroup_memory_peak_at_that_time_bytes=int(m['memory.peak']),task_cgroup_swap_current_bytes=int(m['memory.swap.current']),task_cgroup_oom_kill_at_that_old_sample=int(event['oom_kill']),old_zero_OOM_counter_does_not_prove_current_zero=True)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='same_attempt_resource_and_heartbeat_observation_gap_v1',task_id=t['task_id'],platform_state=t['status'],platform_wall_seconds_at_observation=t['platform_wall_seconds_including_setup'],platform_source=ref(PLATFORM),heartbeat_source=ref(HEARTBEAT),resource_stats_source=ref(STATS),worker_observations=workers,all3worker_heartbeats_older_than180s=True,last_first_batch_production=last,optimizer_step_completed_not_seen_in_saved_bounded_logs=True,actual_native_process_alive_or_terminal_currently_unproven=True,zero_resource_buckets_not_interpreted_as_actual_zero_RAM_or_GPU_utilization=True,host_or_task_OOM_not_confirmed_from_observation_gap=True,first8batch_source_control=ref(P/'interim-old-versus-fused-first8batch-source-check.json'),native_eight_rank_or_both_side_qualification=False,all_registered_final_artifacts_available=False,action='Preserve same task and failed histories; no additional task on affected physical host. Await new authoritative worker/log/terminal evidence; collect original outputs if terminal. Do not retry or stop from stale observation alone.',signals_sent=0,task_stop_restart_or_reconfiguration=0,new_qualified_sequences=0)
(P/'current-resource-and-heartbeat-gap-assessment.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(task_id=result['task_id'],platform_state=result['platform_state'],three_heartbeats_stale=True,last_production=last,task_terminal_not_inferred=True)))
