"""Compile and SDK-adapter controls; no real source download or Task query."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
from types import SimpleNamespace

ROOT=Path('/home/lbin/rbf-legacy-subset-collector-controls-20261102T1234')
source=ROOT/'collect_legacy_saved_subset_via112_once.py'
raw=source.read_bytes()
spec=importlib.util.spec_from_file_location('subset_collector_software_only',source)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
compile(m.REMOTE,'nested_download_source','exec')
compile(m.VERIFY,'nested_saved_reverse_SHA','exec')

class Task:
    def __init__(self):
        self.id=m.TASK
        self.status=SimpleNamespace(value='in_progress')
        self.data=SimpleNamespace(last_worker='synthetic-worker')
        self.artifacts={prefix+'-0036':SimpleNamespace(size=10,hash='a'*64,
            url='http://10.100.34.118:8081/synthetic/'+prefix) for prefix in m.PREFIXES}
        self.reload_count=0
    def reload(self):
        self.reload_count+=1

t=Task()
observed=m.snapshot(t,['0036'])
assert t.reload_count==1
assert observed['worker_id']=='synthetic-worker' and observed['task_id']==m.TASK
assert observed['producer_report_used_as_platform_observation'] is False
assert set(observed['artifacts'])=={prefix+'-0036' for prefix in m.PREFIXES}
assert observed['task_status']=='in_progress'
rejected=[]
for name,mutate in [
    ('wrong_task',lambda t:setattr(t,'id','wrong')),
    ('missing_worker',lambda t:setattr(t.data,'last_worker',None)),
    ('failed_task',lambda t:setattr(t.status,'value','failed')),
    ('missing_registered_file',lambda t:t.artifacts.pop('process-0036')),
]:
    bad=Task();mutate(bad)
    try:m.snapshot(bad,['0036'])
    except (AssertionError,KeyError):rejected.append(name)
    else:raise AssertionError(name)
for value in ('completed','stopped'):
    current=Task();current.status.value=value
    assert m.snapshot(current,['0036'])['task_status']==value
tree=ast.parse(raw)
assert not any(isinstance(node,ast.Import) and any(n.name=='hashlib' for n in node.names)
               for node in tree.body)
assert '8098445cc6e63e14824ebafe2c423110d32d4ee96ae267ed2a19f6db636e59ba' in m.REMOTE
assert '76a7a6e407432c62717e8bc590140239d243b2f609585cb16c6dcc79b41bd69c' in m.REMOTE
assert "runpy.run_path(str(cp),run_name='__main__')" in m.REMOTE
assert 'NoRedirect' in m.REMOTE and 'total<=128*1024**2' in m.REMOTE
assert "row['data']=base64.b64encode((out/name).read_bytes()).decode()" in raw.decode()
for forbidden in ('Task.enqueue','Task.clone','Task.stop','docker stop','CUDA_VISIBLE_DEVICES','setrlimit','sched_setaffinity'):
    assert forbidden not in raw.decode()
result=dict(collector_SHA256=hashlib.sha256(raw).hexdigest(),collector_bytes=len(raw),
    outer_and_two_nested_sources_compile_passed=True,
    SDK_adapter_synthetic_positive_and_terminal_status_variants_passed=True,
    rejected_controls=rejected,original_checker_and_binding_source_pins_present=True,
    Mac_has_no_hashlib_import=True,actual_remote_collector_executed=False,
    actual_Task_query_or_registered_download=False,actual_original30_checker_called=False,
    actual_saved_bytes_verified=False,scientific_acceptance=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
