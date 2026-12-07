"""Record the collected 0056 scopes; never start or mutate experiments."""
from pathlib import Path
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
P = HERE.parent

def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

def load(path):
    return json.loads(Path(path).read_bytes())

def write(path, value, exclusive=False):
    with Path(path).open('x' if exclusive else 'w') as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write('\n')

now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
O = P/'interruption-resolution-20261029T2046/0056/remaining-two-retry-preparation/authorized-attempt'
receipt_path = O/'complete-cross-attempt-five-scope-readback.json'
assert ref(receipt_path)['sha256'] == 'f00e0ee953f7effdeabd33d3ec57dcf1534a47f11f1523ef055ba265ec799d64'
receipt = load(receipt_path)
assert receipt['all_five_numeric_checks_completed_and_read_back']
assert receipt['original_semantic_ATOL_RTOL'] == [1e-8, 1e-8]
assert not receipt['target_trajectory_factor_joined']
for record in receipt['complete_attempt_files'] + list(receipt['reused_original_reports'].values()):
    assert ref(record['path']) == record
completion = load(O/'completion.json')
terminal = load(O/'process-exit.json')
assert terminal['exit_code'] == 0 and terminal['signal'] is None

T = P/'priority-source-aware-transition'
pointer = T/'latest-five-scope-progress.json'
old_ref = load(pointer)
assert ref(old_ref['path']) == old_ref
index = load(old_ref['path'])
assert index['completed_five_scope_sequences'] == 26
assert '0056' not in {x['sequence_id'] for x in index['completed']}
assert [x['sequence_id'] for x in index['active']] == ['0056']
index['historical_interrupted_observations'] = index.pop('active')
index['active'] = []
index['at'] = now
index['previous_snapshot'] = old_ref
index['completed'].append(dict(
    sequence_id='0056', started=completion['started'],
    dispatch=ref(O/'launch.json'), receipt=ref(receipt_path), events=188,
    observed_qualified_five_scopes=True, six_scope_numeric_coverage=False,
    cross_attempt_report_join=True,
    measured={k: completion[k] for k in ('started','numerical_started','finished','wall_seconds','CPU_seconds')},
    executed_scope_timings=completion['stages'],
    reused_scope_names=list(receipt['reused_original_reports']),
    source_readback_previously_completed=True,
    another_large_input_byte_scan_this_snapshot=False))
index['completed_five_scope_sequences'] = len(index['completed'])
index['five_scope_events'] = sum(x['events'] for x in index['completed'])
index['remaining_five_scope_sequence_ids'].remove('0056')
assert index['completed_five_scope_sequences'] == 27 and index['five_scope_events'] == 3532
assert len(index['remaining_five_scope_sequence_ids']) == 19
assert index['complete_six_scope_sequence_ids'] == ['0087']
new_index = T/'five-scope-progress-20261029T2346-collected0056.json'
write(new_index, index, exclusive=True)
write(HERE/'previous-five-scope-pointer.json', old_ref, exclusive=True)
write(pointer, ref(new_index))

operating_path = P/'operating-plan-current.json'
operating = load(operating_path)
operating['at'] = now
snap = operating['current_snapshot']
snap['observations_updated_at'] = now
snap['acceptance_count_reference_time'] = now
snap['teacher3407'].update(five_scope_sequences=27, five_scope_events=3532,
    new_five_scope_sequences_this_step=1, new_complete_six_scope_sequences_this_step=0,
    remaining_five_scope_sequences=19)
operating['evidence_refs']['five_scope'] = ref(new_index)
operating['evidence_refs']['teacher3407_0056_collected_remaining_two'] = ref(receipt_path)
teacher_path = P/'teacher3407-3090-optimized-restart-20261029/dispatch/attempt-observation-20261029T233953442400.summary.json'
teacher = load(teacher_path)
assert teacher['task_id'] == '18abed2123c14d63ac411ec7ea6ba611' and teacher['status'] == 'in_progress'
operating['evidence_refs']['teacher3090_current_internal_progress'] = ref(teacher_path)
snap['teacher3407']['current_progress_evidence'] = ref(teacher_path)
source_path = P/'interruption-resolution-20261029T2046/rank7/retry-preparation/retry-observation-20261029T233931077107.json'
snap['source_batches']['rank7_latest_evidence'] = ref(source_path)
for item in operating['operating_queue']:
    if item['id'] == 'teacher3407_five_scope_supplement':
        item.update(category='resource_or_dependency_wait', state='collected_cross_attempt_five_scope',
            next='0056原188事件五项已完整收集：原三份报告复用，fresh_state/action从头重算并通过原1e-8；本次已结束，勿重复启动。五项共27/46、3532事件，余19序列按各自原授权和资源准入推进；完整六项仍1/46。',
            execution_evidence=ref(receipt_path), current_attempt_complete=True,
            remaining_five_scope_sequences=19, numerical_run_started_this_step=False)
    elif item['id'] in ('teacher3407_optimized_replacement','keep_teacher3407'):
        item['current_progress_evidence'] = ref(teacher_path)
        item['task'] = teacher['task_id']
        item['route'] = '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7; existing sealed8 CPU sequence processes'
        item['next'] = '23:39核验八路numeric计数继续增长；0002完成44878标签，直接进程最近60.003秒CPU+59.98秒。无新的完整目标报告；保持运行，终态后完整SHA读回并按同源合并。'
    elif item['id'] == 'source_remaining23':
        item['execution_evidence'] = ref(source_path)
        item['next'] = '23:39本次rank7来源重读33,962,197,019/50,562,495,004字节，墙钟1小时47分钟，完整归档及35文件SHA仍待收口；后续rank4/2未启动。'
    elif item['id'] == 'readonly_interruption_reconciliation':
        item['next'] = '旧0056和旧rank7中断原因未证实，失败证据保留；新0056两项已完整合格，rank7获批重读仍在途。'
write(operating_path, operating)
step = dict(kind='bounded_goal_step_evidence_v1', at=now,
    classification='progress_collected_0056_original_remaining_two_and_GPU_policy_evidence',
    reason='Collected the approved0056 attempt after clean supervisor terminal; joined exact old3 and new2 reports without changing source headers or numerical gates.',
    new_numeric_acceptance=True, new_numeric_run_started=False,
    new_source_transfer_started=False, new_qualified_sequences=0,
    new_five_scope_sequences=1, new_five_scope_events=188, goal_complete=False,
    completed_actions=['Complete0056 source/cache/16attempt-file SHA readback passed',
        'Preserved original3 reports; fresh_state44857 states/188events/10590predictions and action188events passed1e-8',
        'Recorded27/46 five-scope coverage, while fullsix remains1/46',
        'Preserved GPU-permitted future policy and existing live attempt contracts'],
    new_evidence=[ref(receipt_path), ref(new_index)],
    current_live_evidence=[ref(teacher_path), ref(source_path)],
    new_local_numerical_work=False, new_remote_numerical_work=False,
    existing_remote_task_start_stop_restart_calls=0, scientific_coverage_added=1)
write(HERE/'step.json', step, exclusive=True)
print(json.dumps(dict(index=ref(new_index), step=ref(HERE/'step.json'), five_scope_sequences=27,
    five_scope_events=3532, complete_six_scope_sequences=1)))
