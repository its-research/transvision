"""Actual scheduler/composition, synthetic operations; no scientific execution."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib.util
import json
import os
import threading

root=Path(__file__).absolute().parent
path=root/'single_pass_cohort_executor.py';raw=path.read_bytes();compile(raw,str(path),'exec')
spec=importlib.util.spec_from_file_location('cohort_connection_control_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
loaded=m.modules();scheduler=loaded['eight_sequence_scheduler.py']
env=dict(os.environ);expected=dict(task_id='synthetic-not-Task',worker_id='synthetic')
rows=[dict(sequence_id=str(i).zfill(4),rank=i%4) for i in range(10)]

def trial(fail_operation=False,fail_publication=False):
    lock=threading.Lock();barrier=threading.Barrier(8,timeout=15)
    events=[];live=0;peak=0
    class Operation:
        def execute(self,settings,row):
            nonlocal live,peak
            with lock:live+=1;peak=max(peak,live);events.append(('operation',row['sequence_id']))
            if int(row['sequence_id'])<8:barrier.wait()
            if fail_operation and row['sequence_id']=='0000':
                with lock:live-=1
                raise RuntimeError('synthetic original child failure')
            return dict(sequence_id=row['sequence_id'],actual_upload_performed=False,
                        inventory={'sequence_id':row['sequence_id']},attempt='not-a-real-output')
    class Publisher:
        def publish(self,task,inventory,identity,attempt):
            nonlocal live
            with lock:events.append(('publication',inventory['sequence_id']));live-=1
            if fail_publication and inventory['sequence_id']=='0000':
                raise RuntimeError('synthetic publication failure')
            return dict(sequence_id=inventory['sequence_id'],task_id=identity['task_id'],
                        registered_metadata_matches_original_bytes=True,
                        independent_download_and_saved_SHA_required=True)
    operation=Operation();publisher=Publisher()
    result=scheduler.run_dynamic(rows,8,lambda row:m.compose(row,{},object(),expected,operation,publisher))
    assert peak==8 and live==0
    for sid in result['launched']:
        assert events.count(('operation',sid))==1
        count=events.count(('publication',sid))
        assert count==(0 if fail_operation and sid=='0000' else 1)
        if count:assert events.index(('operation',sid))<events.index(('publication',sid))
    if fail_operation or fail_publication:
        assert len(result['failures'])==1
        # Some successful first-wave futures may finish before the failure is
        # observed; only the original scheduler's observed-failure rule applies.
        assert result['automatic_retry'] is False and result['in_flight_terminated'] is False
        assert all(sid not in result['unlaunched'] for sid in result['launched'])
    else:assert len(result['results'])==10 and not result['failures'] and not result['unlaunched']
    return dict(peak_concurrency=peak,launched=result['launched'],
                successful=len(result['results']),failed=len(result['failures']),
                unlaunched=result['unlaunched'],operation_before_publication=True,
                independent_collection_not_inferred=True)

positive=trial();child_failure=trial(fail_operation=True);upload_failure=trial(fail_publication=True)
assert dict(os.environ)==env
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 pinned_component_imports_passed=True,actual_original_scheduler_used=True,
 positive=positive,child_failure=child_failure,publication_failure=upload_failure,
 whole_external_admission_and_run_admitted_not_executed=True,
 actual_child_launches=0,actual_network_or_ClearML_uploads=0,
 actual_numeric_or_model_execution=False,existing_tasks_modified=False,
 scientific_acceptance=False)
with (root/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
