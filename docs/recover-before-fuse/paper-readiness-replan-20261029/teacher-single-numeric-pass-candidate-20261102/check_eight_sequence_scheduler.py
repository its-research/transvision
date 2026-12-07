"""Compare scheduler AST without importing the environment-mutating old bootstrap."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import eight_sequence_scheduler as scheduler

original=sys.stdin.buffer.read()
def function(source):
    values=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='run_dynamic']
    assert len(values)==1
    return ast.dump(values[0],include_attributes=False)
assert function(original)==function(Path(scheduler.__file__).read_bytes())
before=dict(os.environ)
rows=[dict(sequence_id=str(i)) for i in range(10)]
lock=threading.Lock();active=0;peak=0
def operation(row):
    global active,peak
    with lock:active+=1;peak=max(peak,active)
    time.sleep(0.01)
    with lock:active-=1
    return row['sequence_id']
success=scheduler.run_dynamic(rows,3,operation)
assert set(success['results'])=={str(i) for i in range(10)}
assert not success['failures'] and not success['unlaunched'] and peak<=3
def failure(row):raise RuntimeError('synthetic failure')
failed=scheduler.run_dynamic(rows,1,failure)
assert failed['launched']==['0'] and failed['unlaunched']==[str(i) for i in range(1,10)]
assert len(failed['failures'])==1 and failed['in_flight_terminated'] is False
assert dict(os.environ)==before
result=dict(scheduler_SHA256=hashlib.sha256(Path(scheduler.__file__).read_bytes()).hexdigest(),
    original_bootstrap_source_SHA256=hashlib.sha256(original).hexdigest(),
    run_dynamic_AST_identical=True,original_bootstrap_not_imported=True,
    all10_synthetic_operations_completed_once=True,observed_peak=peak,requested_width=3,
    failure_no_retry_or_later_dispatch=True,environment_unchanged=True,
    actual_sequence_model_Task_executions=0,physical_or_scientific_qualification=False)
with Path('eight-scheduler-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
