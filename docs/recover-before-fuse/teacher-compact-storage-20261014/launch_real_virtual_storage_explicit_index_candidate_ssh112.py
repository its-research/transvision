"""Prepared retry only; explicit approval and failed predecessor are mandatory."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_real_virtual_storage_ssh112 as original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = '/home/lbin/rbf-teacher-rank2-0002-explicit-index-candidate-20261015'
CONTRACT = HERE / 'real-virtual-storage-explicit-index-candidate-contract-20261015.json'
AUTHORIZATION = HERE / 'real-virtual-storage-explicit-index-retry-authorization-20261015.json'


def authorized_contract():
    if not AUTHORIZATION.is_file():
        raise PermissionError('separate explicit authorization for a failed real storage retry is pending')
    authorization = json.loads(AUTHORIZATION.read_bytes())
    raw = CONTRACT.read_bytes()
    assert authorization['approved_retry'] is True and authorization['user_reply'].strip()
    assert authorization['contract_sha256'] == hashlib.sha256(raw).hexdigest()
    assert authorization['launcher_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    contract = json.loads(raw)
    old = json.loads((HERE / 'real-virtual-storage-contract-20261015.json').read_bytes())
    assert contract['resource_contract'] == old['resource_contract']
    assert contract['original_contract_sha256'] == hashlib.sha256(
        (HERE / 'real-virtual-storage-contract-20261015.json').read_bytes()).hexdigest()
    assert contract['prior_real_attempt'] == {
        'root': '/home/lbin/rbf-teacher-rank2-0002-virtual-storage-20261015',
        'PID': 949213, 'must_be_failed_and_exited': True}
    assert contract['existing_numeric_scratch_reservation_bytes'] == 2*1024**3
    proof = HERE / 'explicit-index-storage-entry-linux-readback-20261015/readback-summary.json'
    assert hashlib.sha256(proof.read_bytes()).hexdigest() == contract['Linux_candidate_entry_readback_sha256']
    result = json.loads(proof.read_bytes())
    assert result['status'] == 'completed' and result['Linux_synthetic_candidate_entry_controls'] == 3
    assert result['controls_sha256'] == contract['Linux_candidate_entry_result_sha256']
    for name, spec in contract['candidate_sources'].items():
        data = (ROOT / name).read_bytes()
        assert len(data) == spec['bytes']
        assert hashlib.sha256(data).hexdigest() == spec['sha256'] == result['source_pins'][name]
    return contract, authorization


def programs():
    job = original.JOB
    anchor = 'from run_virtual_teacher_storage_qualification import qualify'
    assert job.count(anchor) == 1
    job = job.replace(anchor,
        "sys.path.insert(0,str(root/'docs/recover-before-fuse/teacher-compact-storage-20261014'))\n"
        'from run_virtual_teacher_storage_explicit_index_candidate import qualify')
    supervisor, deploy = original.programs()
    anchor = 'assert shutil.disk_usage(root.parent).free>'
    pos = deploy.index(anchor)
    gate = """approval=p['retry_authorization']
assert approval['approved_retry'] is True and approval['user_reply'].strip()
assert approval['contract_sha256']==p['contract_sha256']
assert approval['launcher_sha256']==p['launcher_sha256']
reviewed=base64.b64decode(p['files']['reviewed-candidate-contract.json']['data'],validate=True)
assert hashlib.sha256(reviewed).hexdigest()==approval['contract_sha256']
assert json.loads(reviewed)==contract
assert hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==p['contract_canonical_sha256']
failed=pathlib.Path(contract['prior_real_attempt']['root'])
assert not pathlib.Path('/proc/949213').exists(),'original real attempt remains live'
assert json.loads((failed/'supervisor-terminal.json').read_bytes())['returncode']!=0
assert json.loads((failed/'output/job-terminal.json').read_bytes())['status']=='failed'
assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']+2*c['max_compact_bytes']+c['other_reserved_bytes']+contract['existing_numeric_scratch_reservation_bytes']
"""
    deploy = deploy[:pos] + gate + deploy[pos:]
    for name, program in [('job', job), ('supervisor', supervisor), ('deploy', deploy)]:
        compile(program, name, 'exec')
    return job, supervisor, deploy


def main():
    contract, authorization = authorized_contract()  # Must precede network or SDK access.
    from clearml import Task
    from clearml.backend_api.session import Session
    receipt = HERE / 'real-virtual-storage-explicit-index-candidate-launch-20261015.json'
    assert not receipt.exists(), 'preserve prior attempt'
    binding = Path(contract['binding_path']).read_bytes()
    assert hashlib.sha256(binding).hexdigest() == contract['binding_file_sha256']
    assert hashlib.sha256(json.dumps(json.loads(binding), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == contract['binding_canonical_sha256']
    task = Task.get_task(task_id=contract['task_id'])
    coverage = json.loads((HERE / 'teacher1337-full-cohort-coverage-contract.json').read_bytes())
    assert str(task.status) == 'completed'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256'] == coverage['recipe_sha256']
    artifact = task.artifacts['replay-rank2']
    assert (artifact.hash, artifact.size) == (contract['archive_sha256'], contract['archive_bytes'])
    job, supervisor, deploy = programs()
    files = {'job.py': job.encode(), 'supervisor.py': supervisor.encode(),
             'binding.json': binding, 'reviewed-candidate-contract.json': CONTRACT.read_bytes()}
    files.update({name: (ROOT/name).read_bytes() for name in contract['candidate_sources']})
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    token = Session().token
    payload = {'root': REMOTE, 'code_root': original.CODE_ROOT, 'contract': contract,
               'contract_sha256': hashlib.sha256(CONTRACT.read_bytes()).hexdigest(),
               'contract_canonical_sha256': hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest(),
               'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'retry_authorization': authorization, 'source_pins': pins,
               'request': {'url': artifact.url, 'token': token, 'source_pins': pins},
               'files': {name: {'data': base64.b64encode(raw).decode(), 'sha256': pins[name]}
                         for name, raw in files.items()}}
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          'lbin@10.100.35.112', 'python3 -u -c ' + shlex.quote(deploy)],
                         input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout.replace(token, '[REDACTED]'),
              'stderr': run.stderr.replace(token, '[REDACTED]'), 'source_pins': pins,
              'remote_root': REMOTE, 'contract_sha256': payload['contract_sha256'],
              'launcher_sha256': payload['launcher_sha256'],
              'scientific_acceptance': False, 'full_teacher_target_acceptance': False}
    with receipt.open('x') as out:
        json.dump(record, out, indent=2)
    print(json.dumps(record))
    if run.returncode:
        raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
