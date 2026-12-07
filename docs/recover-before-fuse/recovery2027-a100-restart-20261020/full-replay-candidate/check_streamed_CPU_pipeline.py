"""Controller stage gates; worker math, network and remote authority are stubbed."""
from concurrent.futures import Future
import copy
import json
import os
from pathlib import Path
import tempfile

import streamed_CPU_pipeline as pipeline
from bind_semantic_database import digest

HERE=Path(__file__).resolve().parent
plan=json.loads((HERE/'full-submission.json').read_text())['plan']
snapshot=json.loads((HERE/'terminal-task-artifact-snapshot.json').read_text())
receipt=json.loads((HERE/'terminal-receipt-metadata.json').read_text())
events_path=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json')
groups={}
for event in json.loads(events_path.read_text())['events']:
    groups.setdefault(event['sequence_id'],[]).append(event)
counts=json.loads(Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-all-row-independent-numeric-v1-20261004/seed2027/independent-byte-coverage-receipt.json').read_text())['sequence_counts']
rows=[]
indexes=[]
for rank in range(4):
    registered=snapshot['artifacts'][f'replay-rank{rank}']
    assigned=sorted(groups)[rank::4]
    indexes.append(dict(rank=rank,archive_sha256=registered['hash'],archive_bytes=registered['content_size'],
                        databases={s:{} for s in assigned},all_member_bytes_verified=True))
    rows.extend(dict(rank=rank,sequence=s,events=len(groups[s]),database_sha256='1'*64,
                     database_bytes=1,archive_sha256=registered['hash'],factor_rows=counts[s],max_absolute_error=0.0)
                for s in assigned)
job=dict(task_id=pipeline.TASK_ID,producer_status='completed',plan=plan,receipt=receipt,
         events_path=str(events_path),registered_artifacts=snapshot['artifacts'],
         member_index=dict(task_id=pipeline.TASK_ID,ranks=indexes),
         source_files={str((HERE/n).resolve()):digest(HERE/n) for n in ('streamed_CPU_pipeline.py','factor_rows.py')})


def semantic(row):
    base=dict(sequence_id=row['sequence'],events=row['events'],database_sha256=row['database_sha256'])
    structure=dict(base,kind='rbf_independent_recovery_off_history_restricted_structure_mass_v1',
                   atol=1e-8,rtol=1e-8,independent_restricted_support_coverage_verified=True,
                   original_support_coverage_claimed=False)
    action=dict(base,kind='rbf_independent_recovery_off_restricted_action_search_v1',atol=1e-8,rtol=1e-8,
                restricted_action_search_or_capacity_fallback_verified=True,unrestricted_model_regret_accepted=False)
    raw=dict(base,rows=row['factor_rows'],complete_original_sequence=True,
             all_203_features_and_world_state_values_bound_to_raw_cache=True,
             all_contexts_bound_to_exact_first_arrival_history=True)
    return dict(base,all_five_frozen_oracles_returned=True,structure=structure,
                conditional_action_search=action,runtime_raw_cache203_context=raw,
                causal=dict(base,observations=row['factor_rows']),fresh_state=dict(base))


checks={}
original_pool,original_remote=pipeline.ProcessPoolExecutor,pipeline.validate_remote
old_cuda=os.environ.get('CUDA_VISIBLE_DEVICES')
try:
    os.environ['CUDA_VISIBLE_DEVICES']=''
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp).resolve()
        for case in ('positive','factor_worker_failure','missing_factor_sequence','wrong_factor_rows','semantic_worker_failure'):
            calls=[]
            class Pool:
                def __init__(self,*,max_workers,mp_context):
                    assert max_workers==4 and mp_context.get_start_method()=='spawn'
                def __enter__(self):return self
                def __exit__(self,*args):return False
                def submit(self,worker,request,rank,output):
                    stage=worker.__name__;calls.append((stage,rank));future=Future()
                    if (case=='factor_worker_failure' and stage=='factor_rank' and rank==1) or (
                        case=='semantic_worker_failure' and stage=='semantic_rank' and rank==1):
                        future.set_exception(AssertionError('controlled rank failure'));return future
                    selected=copy.deepcopy([r for r in rows if r['rank']==rank])
                    if stage=='factor_rank':
                        if case=='missing_factor_sequence' and rank==0:selected.pop()
                        if case=='wrong_factor_rows' and rank==0:selected[0]['factor_rows']+=1
                        result=dict(rank=rank,sequences=selected,archive_stream={'stub':True},
                                    input_binding={'rows':sum(counts.values())})
                    else:
                        factor_path=Path(request['factor_report_path'])
                        assert digest(factor_path)==request['factor_report_sha256']
                        factors=json.loads(factor_path.read_text())
                        assert factors['full_46_sequence_factor_parity'] is True and len(factors['sequences'])==46
                        assert all(stage0=='factor_rank' for stage0,_ in calls[:4])
                        result=dict(rank=rank,reports={r['sequence']:semantic(r) for r in selected},archive_stream={'stub':True})
                    future.set_result(result);return future
            pipeline.ProcessPoolExecutor=Pool
            pipeline.validate_remote=lambda request:None
            output=root/case
            try:result=pipeline.run(job,output)
            except (AssertionError,RuntimeError):
                assert case!='positive'
                assert (output/'failure.json').exists()
                if case.startswith('factor_') or case in ('missing_factor_sequence','wrong_factor_rows'):
                    assert not any(stage=='semantic_rank' for stage,_ in calls)
                if case=='semantic_worker_failure':
                    assert (output/'independent-full-factor-verification.json').exists()
                    assert list(output.glob('semantic_rank-rank*-failure.json'))
                checks[case]=True
            else:
                assert case=='positive' and result['four_rank_semantic_report_coverage'] is True
                assert result['full_scientific_acceptance'] is False
                assert len(calls)==8 and len(result['sequences'])==46
                checks['all_factors_before_any_semantics_four_spawn_processes']=True
        altered=copy.deepcopy(job);altered['plan']['configuration']['state']['active_limit']+=1
        try:pipeline.run(altered,root/'wrong_plan')
        except AssertionError:checks['changed_original_plan_rejected_before_output']=True
        else:raise AssertionError('changed plan accepted')
        assert not (root/'wrong_plan').exists()
finally:
    pipeline.ProcessPoolExecutor, pipeline.validate_remote=original_pool,original_remote
    if old_cuda is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:os.environ['CUDA_VISIBLE_DEVICES']=old_cuda
report=dict(passed=True,checks=checks,controller_sha256=digest(HERE/'streamed_CPU_pipeline.py'),
            task_network_and_rank_computation_stubbed=True,actual_parallel_runtime_qualified=False,
            real_database_checks=0,scientific_acceptance=False)
(HERE/'streamed-CPU-pipeline-controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
