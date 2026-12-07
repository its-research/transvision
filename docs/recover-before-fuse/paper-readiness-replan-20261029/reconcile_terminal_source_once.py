"""Read preserved evidence and the current transfer log; never launch or retry jobs."""
from pathlib import Path
import base64
import datetime as dt
import hashlib
import json
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = Path('/Volumes/Data/test/recover-before-fuse')
COLLECT = BASE / 'teacher1337-retry0010-terminal-collection-20261029T1134'
SOURCE = BASE / 'teacher1337-remaining23-rank5-source-once-20261028'
PREP = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916'
COMPARE = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028/full0078-trajectory-comparison-20261028T1802'


def read(path):
    return json.loads(Path(path).read_bytes())


def ref(path):
    path = Path(path).resolve()
    data = path.read_bytes()
    return dict(path=str(path), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def stamp(value):
    return dt.datetime.fromisoformat(value.replace('Z', '+00:00'))


def save(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
        out.write('\n')
    return ref(path)


def main():
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    folder = HERE / ('terminal-and-transfer-' + now.strftime('%Y%m%dT%H%M%S'))
    folder.mkdir()
    observed = read(COLLECT / 'SSH-observation.json')
    assert observed['actual_SSH_exit_code'] == 0
    remote = json.loads(observed['stdout'])
    state = remote['state']
    assert not state['Running'] and state['Status'] == 'exited' and state['ExitCode'] == 1
    receipt = read(COLLECT / 'all-small-files-SHA-readback.json')
    assert set(receipt) == set(remote['files']) and len(receipt) == 28
    for name, pin in receipt.items():
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
        local = (COLLECT / 'readback' / name).read_bytes()
        assert len(local) == pin['bytes'] and hashlib.sha256(local).hexdigest() == pin['sha256'], name
        assert local == base64.b64decode(remote['files'][name]['base64'], validate=True), name
    failure = read(COLLECT / 'readback/output/verification/failure.json')
    assert failure['error_type'] == 'TimeoutError'
    assert failure['error'] == 'original 14400-second admission bound reached'
    assert not failure['scientific_acceptance']
    records = []
    for line in (COLLECT / 'readback/numeric.stdout.log').read_text().splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    trajectory = [r for r in records if r.get('stage') == 'independent_teacher_full_search_trajectory']
    assert trajectory[-1]['completed_events'] == 100 and trajectory[-1]['total_events'] == 124
    storage = read(COLLECT / 'readback/output/verification/independent-storage.json')
    assert storage['witnesses'] == 24855 and storage['all_raw_witness_SHA_pass']
    assert storage['typed_tables'] == 374
    assert remote['large_files'][0]['sha256'] == storage['compact_database_sha256']
    old_live = read(HERE / 'live-20261029T113057.json')['112_0010']
    terminal = dict(
        at=now.isoformat(), kind='preserved_failure_full_small_artifact_readback',
        source_attempt='teacher1337-sequence0010-payload-cache-retry',
        container_ID=old_live['container_ID'], state=state,
        observed_at=remote['at'], observed_timezone='UTC epoch in SSH record; docker timestamps UTC',
        StartedAt_BJT=stamp(state['StartedAt']).astimezone(now.tzinfo).isoformat(),
        FinishedAt_BJT=stamp(state['FinishedAt']).astimezone(now.tzinfo).isoformat(),
        wall_seconds=(stamp(state['FinishedAt']) - stamp(state['StartedAt'])).total_seconds(),
        numeric_elapsed_seconds=failure['elapsed_seconds'], original_wall_limit_seconds=14400,
        latest_production=trajectory[-1], final_CPU_seconds=None,
        last_observed_CPU_seconds=old_live['CPU_seconds'], last_CPU_observation=ref(HERE/'live-20261029T113057.json'),
        failure=failure, small_files=receipt, small_files_count=len(receipt),
        small_files_bytes=sum(x['bytes'] for x in receipt.values()),
        all_small_artifacts_local_SHA_and_remote_bytes_equal=True,
        raw_SSH_observation=ref(COLLECT/'SSH-observation.json'),
        small_receipt=ref(COLLECT/'all-small-files-SHA-readback.json'),
        stack=ref(COLLECT/'readback/numeric.stderr.log'), storage=ref(COLLECT/'readback/output/verification/independent-storage.json'),
        large_files_remote_SHA_only=remote['large_files'], large_database_local_readback_complete=False,
        large_files_preserved_remote_root='/home/lbin/rbf-original1337-retry0010-cache-numeric-20261028',
        existing_compressed_input_remote_SHA=remote['existing_source_gzip'],
        timeout_observed_location='frozen trajectory -> verify_candidate -> snapshot -> IndependentRootTree._verify -> json.loads(jumps)',
        location_is_not_a_complete_profile_or_single_bottleneck_proof=True,
        storage_qualification_does_not_complete_six_oracles=True,
        complete_six_oracles=False, factor_2003_rows_run=False, numerical_mismatch_recorded=False,
        OOM_killed=state['OOMKilled'], new_qualified_sequences=0,
        qualified_teacher1337_sequences=10, total_teacher_sequences=46,
        current_once_retry_consumed=True, new_retry_authorized=False, failed_data_deleted=False,
    )
    terminal_ref = save(folder/'0010-terminal-failure-readback.json', terminal)

    independent = read(COMPARE/'independent-readback.json')
    comparison = read(COMPARE/'full-trajectory-comparison.json')
    for name, expected in [('full-trajectory-comparison.json','report_sha256'),
                           ('baseline-result.json','baseline_report_sha256'),
                           ('candidate-result.json','candidate_report_sha256'),
                           ('session-exit-observation.json','session_exit_observation_sha256')]:
        assert ref(COMPARE/name)['sha256'] == independent[expected], name
    baseline = (COMPARE/'baseline-per-label-digests.bin').read_bytes()
    candidate = (COMPARE/'candidate-per-label-digests.bin').read_bytes()
    assert baseline == candidate and len(baseline) == independent['per_label_digest_bytes_compared']
    assert hashlib.sha256(baseline).hexdigest() == independent['per_label_digest_sha256']
    a, b = comparison['baseline'], comparison['candidate']
    assert a['frozen_result']['atol'] == a['frozen_result']['rtol'] == b['frozen_result']['atol'] == b['frozen_result']['rtol'] == 1e-8
    exact_a = dict(a['frozen_result']); exact_b = dict(b['frozen_result'])
    del exact_a['elapsed_seconds']; del exact_b['elapsed_seconds']
    assert exact_a == exact_b
    decision = dict(at=now.isoformat(), kind='existing_full0078_comparison_SHA_recheck_no_new_numeric_run',
                    independent_readback=ref(COMPARE/'independent-readback.json'),
                    complete_comparison=ref(COMPARE/'full-trajectory-comparison.json'),
                    per_label_digest_sha256=hashlib.sha256(baseline).hexdigest(),
                    digest_bytes=len(baseline), events=40, labels=26352, exact_results_equal=True,
                    baseline_wall_seconds=a['wall_seconds'], candidate_wall_seconds=b['wall_seconds'],
                    baseline_CPU_seconds=a['cpu_seconds'], candidate_CPU_seconds=b['cpu_seconds'],
                    candidate_wall_over_baseline=b['wall_seconds']/a['wall_seconds'],
                    candidate_is_faster_in_this_observation=b['wall_seconds'] < a['wall_seconds'],
                    cache=b['cache'], formal_resource_benchmark=False,
                    timing_caveat='one Mac process, baseline before candidate, OS cache and concurrent work not isolated',
                    decision='do not deploy this cache as an established0010speedup; prepare cheaper prefix parsing with independent controls first',
                    full0010_repair_proven=False, new_numeric_acceptance=False,
                    existing_teachers_or_sources_modified=False)
    decision_ref = save(folder/'existing-snapshot-cache-decision.json', decision)

    authorization = read(PREP/'direct-human-five-batch-source-read-once-authorization.json')
    launch = read(PREP/'advance-launch-20261029T113601.json')
    assert authorization['human_approved'] and authorization['maximum_attempts_per_rank'] == 1
    assert launch['authorization_sha256'] == ref(PREP/'direct-human-five-batch-source-read-once-authorization.json')['sha256']
    assert launch['approved_entry_sha256'] == ref(PREP/'read_batch_once.py')['sha256'] == authorization['entry_sha256']
    start = read(SOURCE/'actual-start.json'); admission = read(SOURCE/'resource-admission.json')
    assert start['rank'] == launch['rank'] == 5
    data = (SOURCE/'progress-and-SSH-stderr.log').read_bytes()
    logs = []
    for line in data.splitlines():
        try: value = json.loads(line)
        except json.JSONDecodeError: continue
        if isinstance(value,dict) and value.get('phase') == 'original_archive_stream': logs.append(value)
    assert logs
    phase = 'source_transfer_running'
    terminal_source = {}
    for name in ['actual-exit.json','complete-source-readback.json','failure-preserved.json']:
        if (SOURCE/name).exists(): terminal_source[name] = ref(SOURCE/name)
    if terminal_source:
        phase = 'source_transfer_terminal_requires_receipt_verification'
    process = subprocess.run(['ps','-p',str(start['PID']),'-o','pid=,ppid=,etime=,time=,comm='],text=True,capture_output=True)
    transfer = dict(at=now.isoformat(),kind='bounded_existing_source_transfer_observation',
                    state=phase,rank=5,sequences=authorization['ranks']['5']['sequences'],
                    selected_original_bytes=authorization['ranks']['5']['selected_original_bytes'],
                    actual_start=start, wall_seconds=(now-stamp(start['at'])).total_seconds(),
                    latest_stream_progress=logs[-1],progress_observation_BJT=dt.datetime.fromtimestamp(logs[-1]['observed_at'],now.tzinfo).isoformat(),
                    source_reader_session=32744, source_child_PID=launch['child_pid'],
                    local_SSH_process_readonly=process.stdout.strip(),local_SSH_ps_returncode=process.returncode,
                    numeric_execution=False, source_complete=False, numeric_use_admitted=False,
                    current_rank_once_grant_consumed=True, remaining_unconsumed_ranks=[3,7,4,2],
                    authorization=ref(PREP/'direct-human-five-batch-source-read-once-authorization.json'),
                    launch=ref(PREP/'advance-launch-20261029T113601.json'),
                    actual_start_record=ref(SOURCE/'actual-start.json'),resource_admission=ref(SOURCE/'resource-admission.json'),
                    progress_log_bytes_read=len(data),progress_log_SHA_at_observation=hashlib.sha256(data).hexdigest(),
                    terminal_receipts_present=terminal_source,ETA=None,
                    next='preserve currentstream; only after fullarchive and selectedfiles SHA and success receipt may original sequential controller advance another once-authorizedrank',
                    source_data_deleted=False,other_jobs_changed=False)
    transfer_ref = save(folder/'rank5-transfer-observation.json',transfer)
    result = dict(at=now.isoformat(),terminal_0010=terminal_ref,source_rank5=transfer_ref,
                  cache_decision=decision_ref,new_numeric_acceptance=False,
                  source_transfer_launched_under_existing_explicit_authority=True,
                  current_goal_turn_classification='progress',
                  rationale='Collected0010terminalfailure completely for28smallfiles and preservedremoteDB; startedauthorizedrank5source transfer afteroriginalresource admission; rejected an endtoend-slower snapshotcache as a provenrepair')
    save(folder/'continuation-result.json',result)
    target=HERE/'current-terminal-source-continuation.json'
    if target.exists(): save(folder/'previous-continuation-pointer.json',read(target))
    tmp=HERE/('current-terminal-source-continuation.'+now.strftime('%Y%m%dT%H%M%S')+'.tmp')
    save(tmp,result); tmp.replace(target)
    print(json.dumps({'folder':str(folder),'terminal_0010':terminal_ref,'source_rank5':transfer_ref,
                      'source_wall_seconds':transfer['wall_seconds'],'latest_stream_progress':logs[-1],
                      'cache_candidate_wall_ratio':decision['candidate_wall_over_baseline']},ensure_ascii=False))


if __name__ == '__main__':
    main()
