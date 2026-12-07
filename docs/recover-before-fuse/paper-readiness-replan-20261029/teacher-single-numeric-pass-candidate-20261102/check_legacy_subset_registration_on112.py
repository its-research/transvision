"""Linux synthetic controls only; no actual Task query, source oracle or numerics."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

ROOT = Path('/home/lbin/rbf-legacy-subset-registration-controls-20261102T1231')
spec = importlib.util.spec_from_file_location('legacy_subset_binding', ROOT/'legacy_subset_registration_binding.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
source = (ROOT/'legacy_subset_registration_binding.py').read_bytes()
compile(source, 'legacy_subset_registration_binding.py', 'exec')
root = Path(tempfile.mkdtemp(prefix='saved-fixture-', dir=ROOT))
payloads = {
    'execution': dict(sequence='0036', failure=None, automatic_retry=False, wall_seconds=3.5),
    'independent-targets': dict(sequence_id='0036'),
    'process': dict(exit_code=0, automatic_retry=False),
    'log': 'synthetic fixture; not a scientific report',
}
quartet, artifacts = {}, {}
for prefix, body in payloads.items():
    raw = (body if prefix == 'log' else json.dumps(body)).encode()
    key = prefix+'-0036'
    path = root/key
    path.write_bytes(raw)
    pin = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    quartet[prefix] = dict(relative_path=key, **pin)
    artifacts[key] = dict(task_id=m.TASK, key=key,
                         url='http://10.100.34.118:8081/fixture/'+key, **pin)
records = [dict(sequence_id='0036', quartet=quartet)]
before = dict(kind='legacy_teacher_independent_registration_snapshot_v1', task_id=m.TASK,
              worker_id='synthetic-worker', task_status='in_progress',
              producer_report_used_as_platform_observation=False,
              observed_epoch=100.0, artifacts=artifacts)
after = copy.deepcopy(before)
after.update(task_status='stopped', observed_epoch=101.0)
def run(rows, a, b):
    return m.validate(rows, root, a, b, 'synthetic-worker')
positive = run(records, before, after)
assert positive['whole45_completed_claimed'] is False
assert positive['original30_source_checker_still_required'] is True
cases = [
    ('task', 'after', ('task_id',), 'wrong'),
    ('worker', 'after', ('worker_id',), 'wrong'),
    ('failed_Task', 'after', ('task_status',), 'failed'),
    ('producer_as_platform', 'after', ('producer_report_used_as_platform_observation',), True),
    ('reversed_time', 'after', ('observed_epoch',), 99.0),
    ('changed_registration', 'after', ('artifacts', 'process-0036', 'sha256'), '0'*64),
    ('duplicate_sequence', 'records', (), records+records),
    ('wrong_sequence', 'records', (0, 'sequence_id'), '0087'),
    ('path_escape', 'records', (0, 'quartet', 'process', 'relative_path'), '../outside'),
    ('saved_SHA', 'records', (0, 'quartet', 'process', 'sha256'), '0'*64),
]
rejected = []
for name, group, keys, value in cases:
    objects = copy.deepcopy(dict(records=records, before=before, after=after))
    if not keys:
        objects[group] = value
    else:
        cursor = objects[group]
        for key in keys[:-1]:
            cursor = cursor[key]
        cursor[keys[-1]] = value
    try:
        run(objects['records'], objects['before'], objects['after'])
    except (AssertionError, KeyError, ValueError):
        rejected.append(name)
    else:
        raise AssertionError('accepted invalid binding: '+name)
# Mutate a parsed terminal file and faithfully repin it: byte checks alone must
# not accept a failed child, even under self-consistent fixture registrations.
raw = json.dumps(dict(exit_code=1, automatic_retry=False)).encode()
(root/'process-0036').write_bytes(raw)
badrows = copy.deepcopy(records)
badbefore, badafter = copy.deepcopy(before), copy.deepcopy(after)
pin = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
badrows[0]['quartet']['process'].update(pin)
for obs in (badbefore, badafter):
    obs['artifacts']['process-0036'].update(pin)
try:
    run(badrows, badbefore, badafter)
except AssertionError:
    rejected.append('repinned_failed_child')
else:
    raise AssertionError('failed child accepted')
result = dict(source_SHA256=hashlib.sha256(source).hexdigest(), source_bytes=len(source),
              synthetic_positive_passed=True, negative_controls=rejected,
              original30_checker_called=False, actual_Task_or_registration_queried=False,
              actual_saved_scientific_outputs_verified=False, numerical_execution=False,
              live_tasks_modified=False, scientific_acceptance=False)
with (ROOT/'controls.json').open('x') as handle:
    json.dump(result, handle, indent=2)
print(json.dumps(result))
