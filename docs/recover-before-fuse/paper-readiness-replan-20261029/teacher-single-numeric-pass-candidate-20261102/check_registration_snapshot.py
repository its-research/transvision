"""SDK-object fixtures; no platform connection or real source qualification."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as N
import clearml_registered_output_snapshot as m

class Task:
    id='task'
    status='completed'
    def __init__(self):
        self.data=N(script=N(diff='frozen bootstrap source',entry_point='bootstrap.py'),last_worker='worker')
        self.artifacts={'report':N(size=5,hash='a'*64,url='http://10.100.34.118:8081/report')}
    def reload(self):pass

bindings={'report.json':'report'}
task=Task();before=m.snapshot(task,'task','0087',bindings)
assert m.recheck(task,before,bindings)['all_selected_registration_and_script_fields_unchanged']
passed=[]
for key in ('status','worker','script','entry_point','size','hash','url'):
    changed=Task()
    if key=='status':changed.status='failed'
    elif key=='worker':changed.data.last_worker='other'
    elif key=='script':changed.data.script.diff='modified'
    elif key=='entry_point':changed.data.script.entry_point='other.py'
    else:setattr(changed.artifacts['report'],key,6 if key=='size' else 'different')
    try:m.recheck(changed,before,bindings)
    except (AssertionError,KeyError):passed.append(key)
    else:raise AssertionError('accepted changed registration '+key)
result=dict(source_SHA256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),
    synthetic_start_end_snapshot_passed=True,mutation_rejections=passed,
    actual_platform_queries=0,actual_downloads=0,scientific_acceptance=False)
with Path('registration-snapshot-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
