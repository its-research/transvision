"""Source schema only. Never import/execute the remote controller or numerics."""
from pathlib import Path
import ast
import datetime
import hashlib
import json

P = Path(__file__).resolve().parent.parent
Q = P / 'prefix-jumps-once-candidate/sequence0010-preparation'
C = Path(__file__).resolve().parent


def ref(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def remote_tree(tree):
    return ast.parse(next(n.value.value for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REMOTE' for t in n.targets)))


def main():
    now = datetime.datetime.now().astimezone()
    runtime = ast.parse((Q/'run_sequence0010_payload_cache_retry.py').read_text())
    pre = ast.parse((Q/'preflight_retry0010.py').read_text())
    collector = ast.parse((Q/'collect_retry0010_once.py').read_text())
    controller = remote_tree(ast.parse((Q/'control_retry0010_once.py').read_text()))
    written = {}
    for n in ast.walk(runtime):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'write'
                and len(n.args) > 1 and isinstance(n.args[0], ast.Constant)):
            continue
        value = n.args[1]
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'dict':
            written[n.args[0].value] = {k.arg: ast.unparse(k.value) for k in value.keywords if k.arg}
    assert {'independent-storage.json', 'structural-parse-optimization.json',
            'sequence-numeric-result.json', 'original-factors.json', 'terminal.json'} <= set(written)
    assert written['sequence-numeric-result.json']['original_six_checks_complete_with_source_bound_parser'] == 'True'
    assert 'unchanged_six_oracles_complete' not in written['sequence-numeric-result.json']
    assert written['terminal.json']['sequence_numeric_passed'] == 'True'
    assert written['terminal.json']['verified_scratch_released'] == 'True'
    pre_dicts = [n for n in ast.walk(pre) if isinstance(n, ast.Dict) and any(
        isinstance(k, ast.Constant) and k.value == 'original_input_files_current_SHA' for k in n.keys)]
    assert len(pre_dicts) == 1
    pre_fields = {k.value: ast.unparse(v) for k, v in zip(pre_dicts[0].keys, pre_dicts[0].values)
                  if isinstance(k, ast.Constant)}
    assert pre_fields['real_sequence_numeric_oracle_called'] == pre_fields['model_forward_executed'] == 'False'
    assert pre_fields['whole_schedule_order_and_SHA_passed'] == 'True'
    assert pre_fields['original_input_files_current_SHA'] == '32692'
    assert 'candidate_synthetic_control' in pre_fields
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'update'
               and {'actual_container_exit_code', 'actual_docker_wait_exit_code', 'stdout'} <= {k.arg for k in n.keywords}
               for n in ast.walk(controller))
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'rglob'
               and len(n.args) == 1 and isinstance(n.args[0], ast.Constant) and n.args[0].value == '*'
               for n in ast.walk(remote_tree(collector)))
    assert 'source-stage-manifest.json' in (Q/'collect_retry0010_once.py').read_text()
    assert 'retry0010-complete-source-target-factor-readback.json' in (Q/'collect_retry0010_once.py').read_text()
    manifest = json.loads((Q/'source-stage-manifest.json').read_bytes())
    assert len(manifest['files']) == 20
    for item in manifest['files']:
        pin = ref(item['source'])
        assert pin['bytes'] == item['bytes'] and pin['sha256'] == item['sha256']
    cp = Q/'sequence0010-payload-cache-retry-contract.json'
    contract = json.loads(cp.read_bytes())
    assert contract['sequence_id'] == '0010' and contract['expected_events'] == 124
    assert ref(cp)['sha256'] == 'a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
    assert not list(Q.glob('*-local-once-request.json'))
    D = P/('0010-writer-collector-consumer-source-chain-'+now.strftime('%Y%m%dT%H%M%S'))
    D.mkdir()
    report = dict(at=now.isoformat(), kind='approved0010_actual_writer_collector_versioned_consumer_source_chain_review_v1',
        review_entry=ref(Path(__file__)),
        actual_sources={name: ref(Q/name) for name in ['run_sequence0010_payload_cache_retry.py',
            'control_retry0010_once.py', 'preflight_retry0010.py', 'collect_retry0010_once.py',
            'sequence0010-payload-cache-retry-contract.json', 'source-stage-manifest.json']},
        source_consumer_preparation=ref(C/'source-consumer-preparation.json'),
        runtime_written_report_fields=written, preflight_actual_declared_fields=pre_fields,
        source_stage_file_count=20, source_stage_total_bytes=sum(r['bytes'] for r in manifest['files']),
        source_stage_all_member_SHA_reread=True,
        actual_controller_preflight_terminal_and_stdout_names_match=True,
        existing_collector_reads_all_stage_and_output_files=True,
        versioned_audit_uses_exact_actual_contract_filename=True,
        versioned_audit_demands_new_scoped_protocol_and_all_original_numerical_conditions=True,
        legacy_header_not_added=True, remaining_unresolved_source_schema_mismatch_observed=False,
        current0010_once_slot_not_started=True, real_collected0010_receipt_still_required=True,
        actual_model_numerical_oracle_receipt_audit_or_index_join_executed=False,
        original_controller_runner_collector_or_current_jobs_modified=False,
        full0010_or_Linux_runtime_qualification=False, new_qualified_sequences=0,
        original14400second_once_budget_unchanged=True,
        next='当前0080保持原任务；0010原一次授权须满足串行前驱、完整留证与新鲜112资源后首次执行。')
    save(D/'source-chain-review.json', report)
    S = P/'teacher1337-remaining17-local-storage-preparation-20261030T075419/sequence0062'
    A = S/'attempt-once'
    log = A/'lossless-compaction.stdout.log'
    records = []
    with log.open() as stream:
        for line in stream:
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict):
                records.append(item)
    latest = next(r for r in reversed(records) if r.get('stage') == 'final_witness_readback')
    storage = dict(at=now.isoformat(), kind='existing0062_storage_actual_stage_metadata_v1',
        source_entry=ref(S/'run_storage_once.py'), actual_start=ref(A/'actual-start.json'),
        compaction_stage_start=ref(A/'lossless-compaction-start.json'),
        observed_stage='lossless-compaction/final_witness_readback', latest_logged_progress=latest,
        source_log_path=str(log), source_log_bytes=log.stat().st_size, source_log_mtime=log.stat().st_mtime,
        full_compaction_terminal_present=(A/'lossless-compaction-exit.json').exists(),
        full_storage_collection_present=(S/'complete-storage-qualified-followup.json').exists(),
        next_required=['lossless_compaction_terminal', 'independent_original_storage_readback',
            'lossless_gzip_seal', 'original7_SHA_recheck', 'full_terminal_collection'],
        storage_process_or_numeric_tasks_changed=False, storage_progress_not_numeric_acceptance=True)
    save(D/'existing0062-storage-stage.json', storage)
    old = (P/'operating-plan-current.json').read_bytes()
    (D/'operating-plan.before.json').write_bytes(old)
    operating = json.loads(old)
    operating['at'] = now.isoformat()
    teacher = operating['current_snapshot']['teacher1337']
    teacher['sequence0010_retry_state']['actual_writer_collector_consumer_source_chain_review'] = ref(D/'source-chain-review.json')
    teacher['local_storage_series_current']['current0062_actual_storage_stage'] = ref(D/'existing0062-storage-stage.json')
    operating['evidence_refs']['teacher1337_0010_actual_source_chain_review'] = ref(D/'source-chain-review.json')
    for item in operating['operating_queue']:
        if item['id'] == '0010_source_bound_parser_retry':
            item['actual_source_chain_review'] = ref(D/'source-chain-review.json')
        if item['id'] == 'teacher1337_remaining17_local_lossless_storage_after0055':
            item['current_actual_stage'] = ref(D/'existing0062-storage-stage.json')
    (P/'operating-plan-current.json').write_text(json.dumps(operating, indent=2, ensure_ascii=False)+'\n')
    step = dict(kind='bounded_goal_step_evidence_v1', at=now.isoformat(), classification='progress',
        previous_goal_turn_classification='progress: versioned source consumers prepared and live production counts advanced',
        reason='完成未执行0010真实运行器/控制器/收集器/消费者来源接口对照，20份186891字节成员完整SHA重读且未改入口；0062实际压缩见证阶段有计数，独立存储及完整终态门槛保留。',
        new_numeric_acceptance=False, new_numeric_run_started=False, new_source_transfer_started=False,
        new_qualified_sequences=0, goal_complete=False, new_local_numerical_work=False,
        new_remote_numerical_work=False, existing_remote_task_start_stop_restart_calls=0,
        new_evidence=[ref(D/'source-chain-review.json'), ref(D/'existing0062-storage-stage.json')],
        current_live_evidence=[ref(A/'actual-start.json')],
        verified_wait_handles=[dict(session_id=26164, confirmed_live_this_turn=True),
                               dict(session_id=50117, confirmed_live_this_turn=True)])
    save(D/'bounded-step.json', step)
    print(json.dumps(dict(step=str(D/'bounded-step.json'), current0010_attempt_started=False,
        source_chain_matches=True, storage_stage=latest)))


if __name__ == '__main__':
    main()
