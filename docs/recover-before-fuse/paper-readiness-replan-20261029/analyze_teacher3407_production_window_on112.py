"""Analyze existing counters on112; no diagnostic or experiment process injection."""
from pathlib import Path
import json,subprocess,shlex
P=Path(__file__).absolute().parent
payload=dict(previous=json.loads((P/'teacher3407-current-process-CPU-wall-and-stage-20261101.json').read_text()),current=json.loads((P/'teacher3407-existing-internal-counters-20261101T1116.json').read_text()))
REMOTE=r'''
import json,sys,datetime
v=json.load(sys.stdin);old={r['sequence']:r for r in v['previous']['per_sequence']};latest={}
for r in v['current']['records']:
 k=(r.get('sequence'),r.get('phase'))
 if k not in latest or r.get('observed_epoch',0)>latest[k].get('observed_epoch',0):latest[k]=r
rows=[];capture=datetime.datetime.fromisoformat(v['current']['at']).timestamp()
for sid,b in sorted(old.items()):
 cpu=latest.get((sid,'sequence_CPU_sample'));row=latest.get((sid,'sequence_internal_progress'))
 if not cpu or not row:continue
 p=row['child_record']['progress'];phase=p['current_phase'];before=b['stage_label_counts'].get(phase,{}).get('completed');after=p['label_counts'][phase]['completed']
 span=cpu['wall_seconds']-b['sequence_child_wall_seconds'];epoch_span=cpu['observed_epoch']-b['latest_production_epoch'];dcpu=cpu['CPU_seconds']-b['CPU_cumulative_seconds']
 assert span>0 and dcpu>=0 and before is not None and after>=before
 assert abs(span-epoch_span)<0.1,'producer clock drift over window; do not combine samples'
 dlabels=after-before
 rows.append(dict(sequence=sid,phase=phase,expected_labels_per_stage=b['labels_per_full_stage_expected'],stage_completed=after,stage_started=p['label_counts'][phase]['started'],window_monotonic_child_wall_seconds=span,window_CPU_seconds=dcpu,window_CPU_core_equivalents=dcpu/span,window_labels_completed=dlabels,window_wall_seconds_per_completed_label=span/dlabels if dlabels else None,existing_child_wall_seconds=cpu['wall_seconds'],existing_child_wall_hours=cpu['wall_seconds']/3600,CPU_cumulative_seconds=cpu['CPU_seconds'],tree_verifications_completed=p['tree_verifications_completed'],prefix_rows_submitted_cumulative=p['prefix_rows'],prefix_rows_per_completed_tree=p['prefix_rows']/p['tree_verifications_completed'],producer_reported_epoch=row['observed_epoch'],producer_reported_clock_minus_local_capture_seconds=row['observed_epoch']-capture,producer_clock_is_not_locally_verified_wallclock=True,per_thread_breakdown=False,CPU_or_prefix_counts_do_not_attribute_time_to_individual_functions=True))
print(json.dumps(dict(kind='teacher3407_existing_live_production_cost_window_monotonic_v2',analysis_at_112=datetime.datetime.now().astimezone().isoformat(),API_received_at_Mac=v['current']['at'],task_id=v['current']['task_id'],platform_status_at_capture=v['current']['status'],rows=rows,all_window_wall_durations_from_same_child_monotonic_counters=True,producer_epochs_not_used_as_current_local_wallclock=True,current_processes_have_measured_CPU_and_internal_progress=True,no_stall_demonstrated_during_measured_window=True,full_function_hotspot_profile_not_collected=True,full_task_ETA='unknown',linear_rate_not_a_full_task_ETA=True,diagnostic_only_not_same_resource_performance_evidence=True,new_experiment_or_diagnostic_task_started=False,full_teacher_accepted=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=30);assert r.returncode==0,r.stderr
with (P/'teacher3407-progress-and-repeated-tree-work-monotonic-v2-20261101T1116.json').open('x') as f:f.write(r.stdout+'\n')
v=json.loads(r.stdout);print(json.dumps(dict(at=v['analysis_at_112'],capture=v['API_received_at_Mac'],task=v['task_id'],monotonic_windows_verified=True,sequence0002=next(r for r in v['rows'] if r['sequence']=='0002'),source_clock_issue_explicit=True)))
