from pathlib import Path
import json,datetime,subprocess,hashlib
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
D=Path((P/'current-storage-handoff-path.txt').read_text().strip())
S=P/'teacher1337-remaining17-local-storage-preparation-20261030T075419'
RS=P/'teacher1337-local0005-interruption-storage-retry-preparation-20261031'
def ref(f):
 f=Path(f);b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(f):return json.loads(Path(f).read_bytes())
def save(n,v):
 f=D/n;f.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');return ref(f)
O=read(P/'operating-plan-current.json');t=O['current_snapshot']['teacher1337'];st=t['local_storage_series_current']
assert st['active_sequence']=='0005' and st['count_without_baseline0055']==15
receipt=read(RS/'complete-storage-qualified-followup.json');assert receipt['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and receipt['witnesses']==20113
folder=S/'sequence0004';launch=read(folder/'launch.json');start=read(folder/'attempt-once/actual-start.json')
assert launch['PID']==start['PID']==69797 and launch['entry_sha256']==start['entry_sha256']=='11a7ae15a4d8dc750871cbee9a2ee96b553505ecf38358bd4fc73faa793835b7'
ps=subprocess.run(['/bin/ps','-p','69797','-o','pid=,ppid=,etime=,time=,stat='],capture_output=True,text=True);assert ps.returncode==0
parts=ps.stdout.split();cpu_seconds=sum(float(v)*60**i for i,v in enumerate(reversed(parts[3].split(':'))));at=datetime.datetime.now().astimezone()
assert not (folder/'attempt-once/source-bound-lossless-storage-complete.json').exists()
phase='原7来源完整SHA核对' if not (folder/'attempt-once/lossless-compaction-start.json').exists() else '原无损整理入口已启动'
proof=dict(observed_at=at.isoformat(),sequence='0004',supervisor_PID=69797,actual_started=start['at'],actual_wall_seconds=(at-datetime.datetime.fromisoformat(start['at'])).total_seconds(),current_phase=phase,stage_completion_callback_not_yet_present=True,production_log_mtime=datetime.datetime.fromtimestamp((folder/'supervisor.stdout.log').stat().st_mtime,at.tzinfo).isoformat(),production_log_empty=(folder/'supervisor.stdout.log').stat().st_size==0,current_CPU_sample=dict(process_role='存储监督进程',PID=69797,CPU_cumulative_seconds=cpu_seconds,observed_at=at.isoformat()),PS=ps.stdout,actual_start=ref(folder/'attempt-once/actual-start.json'),launch=ref(folder/'launch.json'),resource_prelaunch=ref(folder/'resource-prelaunch.json'),read_only=True,complete_storage_qualification=False,not_a_numerical_execution=True)
proofpin=save('0004-first-storage-owned-start-observation.json',proof)
bundle=dict(receipt=ref(RS/'complete-storage-qualified-followup.json'),authorization=st.pop('active_retry_authorization'),manifest=st['active_source_aware_manifest'],launch=st['active_actual_launch'])
st.setdefault('completed_specific_retry_records',{})['0005']=bundle;st['qualified_storage_sequences'].append('0005')
st.update(count_without_baseline0055=16,active_sequence='0004',not_started=0,exit_wait_session=84260,evidence=bundle['receipt'],latest0005_full_storage_receipt=bundle['receipt'],active_actual_launch=ref(folder/'launch.json'),active_actual_proof=proofpin,latest_actual_progress=proofpin,latest_current_owned_CPU_and_production=proofpin,actual_wall_seconds_at_observation=proof['actual_wall_seconds'],current_collector=str(RS/'collect_local_storage_once.py'),current_advancer=str(RS/'advance_source_aware_storage.py'))
q=next(x for x in O['operating_queue'] if x['id']=='teacher1337_remaining17_local_lossless_storage_after0055');q.pop('retry_authorization',None)
q.update(current_sequence='0004',completed_sequence_ids=st['qualified_storage_sequences'],remaining_unstarted=0,launch=ref(folder/'launch.json'),completed0005_retry=bundle,collector=str(RS/'collect_local_storage_once.py'),entry=str(folder/'run_storage_once.py'),category='in_progress',interrupted_sequence=None,completed_storage_count=16)
f=P/'current0048-bounded-readonly-20261031T113820/observation.json';a=json.loads(read(f)['stdout']);last=a['last_actual_callback'];assert last['completed_events']==75
obs=datetime.datetime.fromisoformat(a['observed_at']);cb=datetime.datetime.fromtimestamp(last['observed_at'],obs.tzinfo);started=datetime.datetime.fromisoformat(a['actual_started_UTC'].replace('Z','+00:00'))
a0=dict(observed_at=a['observed_at'],container_ID=a['container_ID'],PID=a['PID'],last_actual_callback=last,last_callback_BJT=cb.isoformat(),actual_wall_seconds=(obs-started).total_seconds(),CPU_cumulative_seconds=a['CPU_after']['CPU_seconds'],CPU_delta_seconds=a['CPU_delta_seconds'],sample_wall_seconds=a['sample_wall_seconds'],last50_to75_callback_elapsed_seconds=last['observed_at']-1793412865.937031,actual_production_progress_since_last50_confirmed=True,CPU_alone_not_progress_proof=True,source=ref(f))
ap=save('0048-75-event-callback-and-CPU.json',a0);active=t['current_active_sequence_attempt']
active.update(phase='原轨迹最新实际回调75/153（'+cb.isoformat()+'）；已跨过此前50回调区间，回调之间精确位置未知',observed_at=a['observed_at'],phase_evidence=ap,latest_readonly_CPU_and_production=ap,actual_wall_seconds_at_sample=a0['actual_wall_seconds'],CPU_cumulative_seconds_at_sample=a0['CPU_cumulative_seconds'],last_callback_at=cb.isoformat())
O['evidence_refs']['teacher1337_current0048_CPU_and_callback']=ap
f=P/'teacher3407-3090-optimized-restart-20261029/dispatch/attempt-observation-20261031T113818516575.summary.json';m=read(f);u=O['current_snapshot']['teacher3407'];old=read(u['current_progress_evidence']['path']);assert m['artifacts']==old['artifacts'];ids=sorted(m['sequences'])
growth={sid:{key:m['sequences'][sid]['phase_label_coverage'][key]['completed']-old['sequences'][sid]['phase_label_coverage'][key]['completed'] for key in ['numeric','trajectory']} for sid in ids};assert all(any(v>0 for v in row.values()) for row in growth.values())
u['current_progress_evidence']=ref(f);u['latest_verified_progress'].update(at=m['at'],status=m['status'],evidence=ref(f),registered_artifacts=len(m['artifacts']),active_sequence_ids=ids,phase_label_counts={sid:m['sequences'][sid]['phase_label_coverage'] for sid in ids},phase_growth_since_previous_observation=growth)
gp=save('teacher3407-eight-lane-current-growth.json',dict(at=m['at'],source=ref(f),growth=growth,all8_actual_phase_counts_grew=True,CPU_equivalent_cores_sum=sum(v['comparable_CPU_delta']['equivalent_cores'] for v in m['sequences'].values()),new_registered_artifact_set=False,full46_acceptance=False));O['evidence_refs']['teacher3090_current_internal_progress']=ref(f)
O['evidence_refs']['mainforest2027_current_physical_release_audit']=ref(P/'mainforest2027-current-source-and-release-gate-20261030/release-current-20261031T113820.json')
O['evidence_refs']['teacher1337_current0004_storage_start']=proofpin;O['evidence_refs']['teacher1337_current0005_final_storage_collection']=bundle['receipt'];O['evidence_refs']['current_queue_source_derivation_tool']=ref(P/'derive_current_queue_details.py');O['at']=at.isoformat()
(P/'operating-plan-current.json').write_text(json.dumps(O,ensure_ascii=False,indent=2)+'\n')
step=dict(at=at.isoformat(),kind='bounded_goal_step_evidence_v1',classification='progress',previous_goal_turn_classification='progress',reason='0005原尝试exit0，原收集器完成20113见证、schema/typed-table及压缩/解压完整SHA，存储资格16/17；原资源与来源预检通过后接续原0004首次存储整理及只读退出等待84260，未启动数值或传输。0048轨迹真实回调50到75/153，3090八路内部计数全增长，A100物理准入仍拒绝占用不抢占。',new_numeric_acceptance=False,new_numeric_run_started=False,new_qualified_sequences=0,new_source_transfer_started=False,new_local_numerical_work=False,new_remote_numerical_work=False,new_counterfactual_or_GT_execution=False,new_storage_qualification=1,new_local_storage_first_attempt_started='0004',existing_remote_task_start_stop_restart_calls=0,new_evidence=[bundle['receipt'],proofpin,ap,gp,O['evidence_refs']['mainforest2027_current_physical_release_audit']],verified_wait_handles=[dict(session_id=1205,confirmed_live_this_turn=True),dict(session_id=84260,confirmed_live_this_turn=True)],closed_original_exit_wait=dict(session_id=13593,actual_exit_observed=True,exit_code=0),goal_complete=False)
save('bounded-step.json',step)
print(json.dumps(dict(step=str(D/'bounded-step.json'),storage_count=16,active='0004',new_exit_wait_handle=84260,CPU_supervisor=cpu_seconds,sequence0048_wall=a0['actual_wall_seconds']),ensure_ascii=False))
