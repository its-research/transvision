"""Read current source receipts and one live transfer; never launch or retry work."""
import argparse
import datetime
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
ROOT = P.parent.parent.parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PREP = ROOT / 'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/remaining23-batch-source-preparation-20261028T1916'


def ref(path):
    path = Path(path).resolve()
    b = path.read_bytes()
    return dict(path=str(path), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write('\n')


def cpu_seconds(value):
    parts = list(map(float, value.split(':')))
    return sum(v * (60 ** i) for i, v in enumerate(reversed(parts)))


def comparable_cpu_delta(current, previous):
    """Exited children may have zeroed ps counters; do not invent their CPU."""
    if current['state'].startswith('Z') or previous['state'].startswith('Z'):
        return None
    delta = current['CPU_seconds'] - previous['CPU_seconds']
    assert delta >= 0, 'CPU counter regressed for a non-zombie process'
    return delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--active-rank', type=int, required=True)
    ap.add_argument('--session', type=int, required=True)
    ap.add_argument('--step-dir', type=Path, required=True)
    ap.add_argument('--existing-transfer', action='store_true', help='Observe the same attempt; do not record a new handoff')
    args = ap.parse_args()
    step = args.step_dir.resolve()
    assert step.parent == P and not step.exists()
    step.mkdir()
    now = datetime.datetime.now().astimezone()
    pointer = P/'current-terminal-source-continuation.json'
    old = pointer.read_bytes()
    prior = json.loads(old)
    sys.path.insert(0, str(PREP))
    import advance_one_batch as controller
    import read_batch_once as source
    assert ref(PREP / 'read_batch_once.py')['sha256'] == controller.ENTRY_SHA
    complete, states = [], {}
    rank5_summary = None
    for rank in controller.ORDER:
        c, _, _ = source.bindings(rank)
        source.authorization(controller.AUTH, controller.AUTH_SHA, rank, c)
        out = BASE / f'teacher1337-remaining23-rank{rank}-source-once-20261028'
        receipt = out / 'complete-source-readback.json'
        if receipt.exists():
            assert not (out / 'failure-preserved.json').exists()
            controller.completed_receipt(receipt, c)
            report = json.loads(receipt.read_bytes())
            start = json.loads((out / 'actual-start.json').read_bytes())
            exit_record = json.loads((out / 'actual-exit.json').read_bytes())
            assert exit_record['actual_SSH_exit_code'] == 0
            wall = (datetime.datetime.fromisoformat(exit_record['at']) - datetime.datetime.fromisoformat(start['at'])).total_seconds()
            summary = dict(at=now.isoformat(), state='source_readback_complete', rank=rank,
                           sequences=c['sequences'], selected_original_bytes=c['selected_original_bytes'],
                           actual_start=start, actual_exit=exit_record, final_wall_seconds=wall,
                           full_archive_and_member_SHA_readback=ref(receipt),
                           original_archive_bytes=c['registered_archive_bytes'],
                           original_archive_sha256=c['registered_archive_sha256'],
                           all_original_file_members=c['all_original_file_members_to_verify'],
                           all_original_directory_members=c['all_original_directory_members_to_verify'],
                           selected_members=c['selected_member_count'], resource_admission=ref(out/'resource-admission.json'),
                           final_CPU_seconds=None, CPU_final_unknown_after_process_exit=True,
                           receipt_schema_and_selected_file_sizes_rechecked=True,
                           full_selected_file_SHA_reread_performed_by_original_collector=True,
                           another_full_large_payload_hash_pass_this_observation=False,
                           source_complete=True, numeric_execution=False, teacher_target_accepted=False,
                           new_qualified_sequences=0)
            destination = step / f'rank{rank}-complete-source-summary.json'
            save(destination, summary)
            complete.append(ref(destination))
            if rank == 5:
                rank5_summary = ref(destination)
            states[str(rank)] = 'source_readback_complete'
        elif (out / 'failure-preserved.json').exists():
            states[str(rank)] = 'failed_preserved'
        elif (out / 'actual-start.json').exists():
            states[str(rank)] = 'source_transfer_running'
        elif (PREP / f'rank{rank}-attempt-consumed.json').exists():
            states[str(rank)] = 'attempted_not_confirmed_running'
        else:
            states[str(rank)] = 'not_started'
    assert states[str(args.active_rank)] == 'source_transfer_running'
    assert not any(v in ('failed_preserved', 'attempted_not_confirmed_running') for v in states.values())
    assert sum(v == 'source_transfer_running' for v in states.values()) == 1
    rank = args.active_rank
    c, _, _ = source.bindings(rank)
    out = BASE / f'teacher1337-remaining23-rank{rank}-source-once-20261028'
    assert not any((out/n).exists() for n in ('actual-exit.json','failure-preserved.json','complete-source-readback.json'))
    start = json.loads((out/'actual-start.json').read_bytes())
    launches = [q for q in sorted(PREP.glob('advance-launch-*.json')) if json.loads(q.read_bytes())['rank'] == rank]
    assert len(launches) == 1
    launch = json.loads(launches[0].read_bytes())
    reader_pid, ssh_pid = launch['child_pid'], start['PID']
    process_text = subprocess.check_output(['ps','-p',str(reader_pid)+','+str(ssh_pid),'-o','pid=,ppid=,etime=,time=,state='], text=True)
    processes = {}
    for line in process_text.splitlines():
        pid, ppid, elapsed, cpu, state = line.split()
        processes[pid] = dict(PID=int(pid), parent_PID=int(ppid), elapsed_text=elapsed,
                             CPU_seconds=cpu_seconds(cpu), state=state)
    assert str(reader_pid) in processes and str(ssh_pid) in processes
    progress, transport_events = [], []
    with (out/'progress-and-SSH-stderr.log').open('rb') as stream:
        stream.seek(max(0, (out/'progress-and-SSH-stderr.log').stat().st_size - 16000))
        for line in stream.read().decode(errors='replace').splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            transport_events.append(item)
            if item.get('phase') == 'original_archive_stream':
                progress.append(item)
    latest = progress[-1] if progress else None
    transport_latest = transport_events[-1] if transport_events else None
    source_stage = ('local_member_readback_pending' if transport_latest and
                    transport_latest.get('phase') == 'single_XZ_finalized' else 'original_archive_stream')
    remaining = [r for r in controller.ORDER if states[str(r)] == 'not_started']
    live = dict(at=now.isoformat(), kind='bounded_existing_source_transfer_observation',
                state='source_transfer_running', rank=rank, sequences=c['sequences'],
                selected_original_bytes=c['selected_original_bytes'], actual_start=start,
                wall_seconds=(now-datetime.datetime.fromisoformat(start['at'])).total_seconds(),
                latest_stream_progress=latest,
                current_stage=source_stage, latest_transport_event=transport_latest,
                progress_observation_BJT=datetime.datetime.fromtimestamp(latest['observed_at'],now.tzinfo).isoformat() if latest else None,
                source_reader_session=args.session, source_child_PID=reader_pid, local_processes=processes,
                CPU_delta_seconds=None, CPU_delta_reason='First observed sample of this new attempt; no comparable prior CPU sample.',
                numeric_execution=False, numeric_use_admitted=False, source_complete=False,
                current_rank_once_grant_consumed=True, remaining_unconsumed_ranks=remaining,
                source_states=states, completed_source_batches=complete,
                authorization=ref(controller.AUTH), launch=ref(launches[0]), actual_start_record=ref(out/'actual-start.json'),
                resource_admission=ref(out/'resource-admission.json'),
                current_Mac_external_disk_free_bytes=shutil.disk_usage(BASE).free,
                current_Mac_required_free_before_start_bytes=2*c['selected_original_bytes']+source.RESERVE,
                terminal_receipts_present={}, ETA=None, other_jobs_changed=False, source_data_deleted=False,
                next=f'rank{rank}正在原授权来源传输；保留同一进程，完整归档和全部成员SHA通过后，重新资源准入再按顺序读取下一组。来源合格不等于数值验收。')
    previous_ref = prior.get('current_source_transfer')
    if args.existing_transfer and previous_ref:
        assert ref(previous_ref['path']) == previous_ref
        previous = json.loads(Path(previous_ref['path']).read_bytes())
        assert previous['rank'] == rank and previous['actual_start'] == start
        assert previous['source_child_PID'] == reader_pid
        delta = {pid: comparable_cpu_delta(item, previous['local_processes'][pid])
                 for pid, item in processes.items()}
        live.update(previous_observation=previous_ref, CPU_delta_seconds=delta,
                    CPU_delta_wall_seconds=(now-datetime.datetime.fromisoformat(previous['at'])).total_seconds(),
                    CPU_delta_reason='Same actual start and same PIDs. A zombie child has no usable final ps CPU counter; its delta is unknown.',
                    noncomparable_CPU_PIDs=[pid for pid, value in delta.items() if value is None])
        if latest and previous.get('latest_stream_progress'):
            live['previous_stream_progress'] = previous['latest_stream_progress']
    live_path = step / f'rank{rank}-transfer-observation.json'
    save(live_path, live)
    (step/'previous-current-terminal-source-continuation.json').write_bytes(old)
    updated = dict(prior, at=now.isoformat(), source_rank5=rank5_summary,
                   current_source_transfer=ref(live_path), completed_source_batches=complete,
                   current_goal_turn_classification=('verified_existing_source_transfer' if args.existing_transfer else 'source_readback_and_authorized_next_batch'),
                   rationale=(f'Same rank{rank} attempt observed; no new transfer or numerical experiment started.' if args.existing_transfer else f'Prior source batches have complete original SHA receipts; fresh admission and one existing grant advanced rank{rank}. Numerical coverage unchanged.'),
                   source_transfer_started_this_step=not args.existing_transfer,
                   source_transfer_launched_under_existing_explicit_authority=True)
    assert pointer.read_bytes() == old
    temp = pointer.with_name('current-terminal-source-continuation.json.new')
    save(temp, updated)
    temp.replace(pointer)
    print(json.dumps(dict(step_directory=str(step), active_rank=rank, source_states=states,
                         latest_stream_progress=latest, wall_seconds=live['wall_seconds'],
                         reader_CPU_seconds=processes[str(reader_pid)]['CPU_seconds'],
                         completed_source_batches=len(complete), numerical_acceptance=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
