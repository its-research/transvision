"""Reconcile collected results and bounded observations; no experiment calls."""
from pathlib import Path
import copy, datetime, hashlib, json

H = Path(__file__).resolve().parent
P = H.parent

def read(path):
    return json.loads(Path(path).read_bytes())

def ref(path):
    p = Path(path).resolve(); b = p.read_bytes()
    return dict(path=str(p), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())

def pin(value):
    assert ref(value['path']) == value
    return read(value['path'])

def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2); f.write('\n')

now = datetime.datetime.now().astimezone().isoformat()
op_path = P/'operating-plan-current.json'
save(H/'operating-plan-before-complete0048-handoff.json', read(op_path))
o = read(op_path); snap = o['current_snapshot']; t = snap['teacher1337']
q = {r['id']:r for r in o['operating_queue']}
done = read(H/'0048-complete-result-and-runtime.json')
receipt = pin(done['complete_collection']); idx = pin(done['source_and_model_join'])
assert receipt['original_six_numeric_oracles_passed'] and receipt['all7_original_source_members_current_SHA_reread']
assert idx['full_scoped_qualified_sequences'] == 15 and idx['remaining_target_sequences'] == 31
assert idx['factor_qualified_rows'] == 47222 and not idx['full46_accepted']
obs = read(H/'0016-original-start-and-bounded-CPU-observation.json')
assert obs['actual_SSH_exit_code'] == 0
v = json.loads(obs['stdout']); launch = read(H/'authorized-numeric-launch.json')
la = json.loads(launch['stdout']); assert la['container_ID'] == v['container_ID']
assert v['state_after']['Running'] and v['PID'] == 444214
grant = read(H/'same-existing-first0016-source-bound-once-authorization.json')
assert grant['approved'] and grant['execution_count'] == 1
latest = v['callbacks'][-1]
assert latest['stage'] == 'independent_witness_readback'
started = datetime.datetime.fromisoformat(v['state']['StartedAt'].replace('Z','+00:00'))
observed = datetime.datetime.fromisoformat(v['CPU_after']['at'])
pre = v['preflight_state']
pre_seconds = (datetime.datetime.fromisoformat(pre['FinishedAt'].replace('Z','+00:00')) - datetime.datetime.fromisoformat(pre['StartedAt'].replace('Z','+00:00'))).total_seconds()
stage_seconds = datetime.datetime.fromisoformat(v['stage_complete_mtime']).timestamp() - v['stage_admission']['at']
current = dict(status='running_first_authorized_full_attempt', sequence='0016', seed=1337,
    events=143, factor_rows=3469,
    phase='原独立见证读取已到'+str(latest['rows'])+'行；尚未完整事件终态',
    observed_at=v['CPU_after']['at'], phase_evidence=ref(H/'0016-original-start-and-bounded-CPU-observation.json'),
    authorization=ref(H/'same-existing-first0016-source-bound-once-authorization.json'),
    preparation=ref(P/'teacher1337-unused-own-decoded-resource-admission-20261030/sequence0016/complete-entry-and-collection-preparation.json'),
    stage_terminal=ref(H/'authorized-stage.json'), preflight_passed=ref(H/'authorized-preflight.json'),
    actual_numeric_launch=ref(H/'authorized-numeric-launch.json'),
    predecessor_original_full_collection=done['complete_collection'], current_source_model_join=done['source_and_model_join'],
    container_ID=v['container_ID'], PID=v['PID'], actual_started_UTC=v['state']['StartedAt'],
    numeric_exit_wait_session=45681, added_CPU_RAM_thread_affinity_or_GPU_limits=False,
    complete_six_oracle_or_factor_acceptance=False, ETA='unknown',
    actual_wall_seconds_at_sample=(observed-started).total_seconds(),
    CPU_cumulative_seconds_at_sample=v['CPU_after']['CPU_seconds'], CPU_delta_seconds=v['CPU_delta_seconds'],
    CPU_sample_wall_seconds=v['sample_wall_seconds'], prior_stage_wall_seconds=stage_seconds,
    prior_preflight_wall_seconds=pre_seconds, stages_timed_separately=True)
save(H/'0016-current-source-bound-first-attempt.json', current)
prior = copy.deepcopy(t['current_active_sequence_attempt'])
assert prior['sequence'] == '0048'
prior.update(status='completed_original_full_six_factor_and_same_source_join', complete_six_oracle_or_factor_acceptance=True,
    phase='原153事件六项和2672因子已完整收集、来源模型同源汇合通过',
    complete_collection=done['complete_collection'], final_runtime=ref(H/'0048-complete-result-and-runtime.json'),
    actual_wall_seconds=done['actual_container_wall_seconds'], actual_exit_UTC=done['actual_exit_UTC'],
    original_wait_session_closed_with_exit0=True)
t['historical_sequence0048_final_attempt'] = prior
t['sequence0048_current_first_attempt'] = prior
t['sequence0016_current_first_attempt'] = current
t['current_active_sequence_attempt'] = current
t.update(full_sequences=15, remaining=31, qualified_events=1913, qualified_labels=1437681,
    qualified_factor_rows=47222, current_qualified_index=done['source_and_model_join'])
o['evidence_refs']['teacher1337_current_qualified_source_model_index'] = done['source_and_model_join']
o['evidence_refs']['teacher1337_current0016_first_attempt'] = ref(H/'0016-current-source-bound-first-attempt.json')
loc = t['remaining_source_locality']
loc.update(currently_numeric_unqualified=31, materialized_still_unqualified=31,
    current_numeric_unqualified_sequences=31, current_numeric_index=done['source_and_model_join'], latest_qualified_index=done['source_and_model_join'])
old_unused = P/'teacher1337-next0005-0004-entry-preparation-20261031/current-thirteen-unused-complete-entry-index.json'
unused = read(old_unused); assert len(unused['unused_full_entry_preparations']) == 13
unused['unused_full_entry_preparations'] = [x for x in unused['unused_full_entry_preparations'] if x['sequence'] != '0016']
assert len(unused['unused_full_entry_preparations']) == 12
unused.update(at=now, prepared_count=12, unused_complete_entry_count=12,
    qualified_sequences=15, remaining_unqualified_sequences=31, current_qualified_index=done['source_and_model_join'],
    previous_index=ref(old_unused), current_running0016_not_unused=True, current0048_fully_qualified=True,
    index_scope='12 locally unused complete entries;0016 active excluded;0010 retry separate;fresh remote checks required')
unused.pop('current_running0048_not_unused', None)
save(H/'current-twelve-unused-after0016-stage-index.json', unused)
t['unused_complete_entry_current_index'] = ref(H/'current-twelve-unused-after0016-stage-index.json')
replacements = t['unused_sequence_current_preparation_replacements']
t.setdefault('consumed_current_preparation_replacements', []).extend(x for x in replacements if x['sequence']=='0016')
t['unused_sequence_current_preparation_replacements'] = [x for x in replacements if x['sequence']!='0016']
q['teacher1337_remaining36']['unused_complete_entry_current_index'] = t['unused_complete_entry_current_index']
q['teacher1337_first0048_and0016_complete_once']['completed0048_original_collection'] = done['complete_collection']

storage = t['rank1_local_storage_series_current']; handoff = read(H/'rank1-qualified0082-first0068-handoff.json')
sr = pin(handoff['predecessor0082_complete_receipt'])
storage['completed_attempts'].append(dict(actual_attempt=storage['actual_attempt'],
    complete_receipt=handoff['predecessor0082_complete_receipt'], original_wait_session_closed=True,
    prior_readonly_progress=storage.get('latest_readonly_progress')))
storage.update(qualified_storage_sequences=['0022','0035','0050','0082'],count=4,
    active_sequence='0068',not_started=1,actual_attempt=handoff,exit_wait_session=87121,
    latest_complete_receipt=handoff['predecessor0082_complete_receipt'],
    latest_readonly_progress=ref(H/'0068-bounded-readonly-progress.json'))
sp = read(H/'0068-bounded-readonly-progress.json')
storage.update(last_observed_phase=sp['phase'],phase_observed_at=sp['at'])
storage.pop('last_observed_witnesses',None)
rq=q['teacher1337_rank1_six_lossless_storage_preparation']
rq.update(state='4of6_storage_qualified_first0068_running',current_attempt=handoff,exit_wait_session=87121)
rq['completed_storage_receipts'].append(handoff['predecessor0082_complete_receipt'])
rq['next']='0022/0035/0050/0082四项原存储收集已完整通过；0082墙钟2422.827秒。0068于15:58:03首次启动，原退出等待87121；终态及完整来源/见证/表/SHA收集通过后再接续0001。rank0仍须等待rank1全部6项；此处不增加数值资格。'
q['teacher1337_rank0_six_lossless_storage_preparation']['next']='rank1现4/6存储合格、0068整理运行，之后0001；须六项原收集全部通过才按原顺序开展rank0六项，不把存储资格计为数值验收。'

dispatch=P/'teacher3407-3090-optimized-restart-20261029/dispatch'
monitor_path=dispatch/'attempt-observation-20261031T160418184991.summary.json'
monitor=read(monitor_path); previous=read(dispatch/'attempt-observation-20261031T154205508903.summary.json')
u=snap['teacher3407'];u.setdefault('prior_verified_progress_records',[]).append(u['latest_verified_progress'])
active=sorted(monitor['sequences'])
growth={sid:{phase:row['completed']-previous['sequences'][sid]['phase_label_coverage'][phase]['completed'] for phase,row in monitor['sequences'][sid]['phase_label_coverage'].items()} for sid in active}
u['current_progress_evidence']=ref(monitor_path)
u['latest_verified_progress']=dict(at=monitor['at'],status=monitor['status'],task_id=monitor['task_id'],
    evidence=ref(monitor_path),registered_artifacts=len(monitor['artifacts']),active_sequence_ids=active,
    phase_label_counts={sid:monitor['sequences'][sid]['phase_label_coverage'] for sid in active},
    phase_growth_since_previous_observation=growth,previous_observation=ref(dispatch/'attempt-observation-20261031T154205508903.summary.json'),
    CPU_scope='direct_numeric_processes_only',equivalent_cores=sum(monitor['sequences'][sid]['comparable_CPU_delta']['equivalent_cores'] for sid in active),
    new_accepted_sequences=0,full46_original_transport_pending=True)
u['current_evidence_time']=monitor['at']
o['evidence_refs']['teacher3090_current_internal_progress']=ref(monitor_path)
release=P/'mainforest2027-current-source-and-release-gate-20261030/release-current-20261031T160511.json'
rr=read(release);assert not rr['physical_idle_admitted'] and not rr['new_attempt_started']
workers=ref(H/'current-workers-and-blocked-tasks.json')
o['evidence_refs']['mainforest2027_current_physical_release_audit']=ref(release)
o['evidence_refs']['current_A100_resource_observation']=workers
o['evidence_refs']['current_resource_observation']=workers
forest=snap['mainforest2027'];forest.update(latest_resource_wait=ref(release),safe_four_GPU_group_available=False,
    source_and_existing_once_authority_current_preflight=ref(release),
    latest_physical_availability=dict(at=read(workers['path'])['at'],observation=workers,
        whole8_worker_reserves_all8=True,safe_four_GPU_group_available=False,eight_GPU_queue_waiting_tasks=1))
snap['observations_updated_at']=now
snap['acceptance_count_reference_time']=idx['at']
o['at']=now
op_path.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
step=dict(at=now,kind='bounded_goal_step_evidence_v1',classification='progress',
    reason='0048 original six checks, factors, full source readback and model join qualified;0016 existing once authorized handoff launched after fresh admission;0082 storage qualified and0068 active; live ClearML evidence refreshed.',
    new_evidence=[done['complete_collection'],done['source_and_model_join'],ref(H/'0016-current-source-bound-first-attempt.json'),handoff['predecessor0082_complete_receipt'],ref(H/'rank1-qualified0082-first0068-handoff.json'),t['unused_complete_entry_current_index']],
    current_live_evidence=[ref(monitor_path),ref(release),workers,ref(H/'0068-bounded-readonly-progress.json')],
    new_numeric_acceptance=True,new_numeric_run_started=True,new_source_transfer_started=True,new_qualified_sequences=1,goal_complete=False)
save(H/'bounded-step.json',step)
print(json.dumps(dict(qualified=15,remaining=31,active='0016',start=current['actual_started_UTC'],stage_seconds=stage_seconds,preflight_seconds=pre_seconds,unused=12,rank1_storage=4,step=str(H/'bounded-step.json'))))
