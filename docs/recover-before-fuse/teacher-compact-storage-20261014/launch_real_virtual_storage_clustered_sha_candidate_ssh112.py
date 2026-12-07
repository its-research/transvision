"""Reviewable selected-page candidate. New human retry approval required."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import launch_real_virtual_storage_selected_pages_candidate_ssh112 as old_entry
previous=old_entry.previous

HERE=previous.HERE
ROOT=previous.ROOT
original=previous.original
REMOTE='/home/lbin/rbf-teacher-rank2-0002-clustered-sha-candidate-20261016'
CONTRACT=HERE/'real-virtual-storage-clustered-sha-candidate-contract-20261016.json'
AUTHORIZATION=HERE/'real-virtual-storage-clustered-sha-retry-authorization-20261016.json'
SOURCE_NAMES=('run_virtual_teacher_storage_clustered_sha_candidate.py',
 'sequential_sha_pages_candidate.py','window_admission_page_cache_candidate.py',
 'compact_verified_pages_release_hook_candidate.py','selective_sqlite_page_cache_candidate.py',
 'unbuffered_indexed_archive_candidate.py','indexed_archive_from_binding_candidate.py',
 'guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py')
TOOL_SOURCES=previous.TOOL_SOURCES+('tools/event_track_v2x/compact_teacher_database.py',
 'transvision/models/event_track_v2x/compact_witness_storage.py')
digest=previous.digest
canonical=previous.canonical


LATEST_FAILURE_GUARD = r"""
latest=contract['latest_failed_storage_attempt'];latestroot=pathlib.Path(latest['root'])
for pid in (latest['supervisor_PID'],latest['guard_PID']):
 assert not pathlib.Path('/proc/'+str(pid)).exists(),'latest failed attempt must remain terminal'
latestinfo=json.loads(subprocess.check_output(['docker','inspect',latest['container_id']],text=True))[0]
assert latestinfo['Id']==latest['container_id'] and not latestinfo['State']['Running']
assert latestinfo['State']['ExitCode']==137 and latestinfo['State']['OOMKilled'] is False
for name,pin in latest['terminal_files'].items():
 assert hashlib.sha256((latestroot/name).read_bytes()).hexdigest()==pin
assert json.loads((latestroot/'supervision/guard/terminal.json').read_bytes())['action']=='stopped_at_original_wall'
expected=latest['preserved_output_file_sizes']
actual={str(f.relative_to(latestroot/'output')):f.stat().st_size for f in (latestroot/'output').rglob('*') if f.is_file()}
assert actual==expected,'preserve all existing partial database/journal and inspect any change'
assert not any(f.is_symlink() for f in (latestroot/'output').rglob('*'))
"""

def programs():
    job,supervisor,deploy=old_entry.programs()
    anchor='from run_virtual_teacher_storage_selected_pages_candidate import qualify'
    assert job.count(anchor)==1
    job=job.replace(anchor,'from run_virtual_teacher_storage_clustered_sha_candidate import qualify')
    anchor="assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']"
    assert deploy.count(anchor)>=1
    deploy=deploy.replace(anchor,LATEST_FAILURE_GUARD+anchor,1)
    for label,source in [('job',job),('supervisor',supervisor),('deploy',deploy)]:compile(source,label,'exec')
    return job,supervisor,deploy


def verify_contract(contract):
    raw=(HERE/'real-virtual-storage-selected-pages-candidate-contract-20261015.json').read_bytes()
    assert digest(raw)==contract['baseline_selected_contract_sha256']
    baseline=json.loads(raw);old_entry.verify_contract(baseline)
    for key in ('resource_contract','task_id','archive_sha256','archive_bytes','member_name',
        'binding_path','binding_file_sha256','binding_canonical_sha256','expected_scan_source_pins',
        'software_result_sha256','predecessor','prior_real_attempt','prior_entry_failure',
        'last_failed_storage_attempt','existing_numeric_scratch_reservation_bytes',
        'source_page_cache_max_bytes','source_integrity_cache_phase_max_file_bytes',
        'compact_plus_rollback_journal_max_file_bytes','raw_plus_sealed_max_file_bytes',
        'source_cache_released_before_any_compact_creation'):
        assert contract[key]==baseline[key],key
    assert contract['scientific_acceptance'] is contract['full_teacher_target_acceptance'] is False
    assert contract['original_failed_results_preserved'] is True
    assert contract['fixed_admission_policy']=={'window_bytes':4194304,'modulus':4,'phase':0}
    assert contract['sequential_SHA_window_bytes']==16777216 and contract['SQLite_window_bytes']==4194304
    expected={str((HERE/n).relative_to(ROOT)) for n in SOURCE_NAMES}|set(TOOL_SOURCES)
    assert set(contract['candidate_sources'])==expected
    for name,spec in contract['candidate_sources'].items():
        content=(ROOT/name).read_bytes();assert len(content)==spec['bytes'] and digest(content)==spec['sha256']
        if name in baseline['candidate_sources']:
            assert spec==baseline['candidate_sources'][name]
    generated=dict(zip(('job','supervisor','deploy'),programs()))
    assert set(contract['program_sha256'])==set(generated)
    for label,pin in contract['program_sha256'].items():assert digest(generated[label].encode())==pin
    assert contract['program_sha256']['supervisor']==baseline['program_sha256']['supervisor']
    assert generated['job'].replace('from run_virtual_teacher_storage_clustered_sha_candidate import qualify',
        'from run_virtual_teacher_storage_selected_pages_candidate import qualify')==old_entry.programs()[0]
    latest=contract['latest_failed_storage_attempt']
    assert latest['root']==old_entry.REMOTE and latest['container_id']=='b2a64e7fcd8c9dd95afd1a8b5c8683be3705330c54e89c9f898b81b9e62e17bb'
    assert (latest['supervisor_PID'],latest['guard_PID'])==(1008906,1009023)
    assert latest['preserved_output_file_sizes']=={'qualified/selected-source-cache.json':470,
        'qualified/compact.sqlite':5814738944,'qualified/compact.sqlite-journal':12824}
    failure=HERE/'selected-pages-storage-failure-readback-20261016'
    assert set(latest['terminal_files'])=={'supervision/supervisor-terminal.json','supervision/guard/terminal.json'}
    for name,pin in latest['terminal_files'].items():assert digest((failure/name).read_bytes())==pin
    for label,proof in contract['combined_Linux_readbacks'].items():
        data=(ROOT/proof['path']).read_bytes();assert digest(data)==proof['sha256'];result=json.loads(data)
        assert result['status']=='completed' and result['tests']==14 and result['failures']==result['errors']==0
        assert result['exact_clustered_sequential_SHA_storage_entry_exercised'] and result['original_storage_oracles_unchanged']
        assert result['RAM_bytes']==2147483648 and result['swap_bytes']==0 and result['network_disabled'] is True
        assert result['CPU_affinity']==([0] if label=='production_prefix' else [2])
        if label=='production_prefix':
            assert result['production_prefix_sha256']==digest(generated['job'].split('binding_raw=',1)[0].encode())
        for name,spec in contract['candidate_sources'].items():
            pins=result['source_pins'];assert pins.get(name,pins.get(Path(name).name))==spec['sha256'],name
    assert set(contract['combined_Linux_readbacks'])=={'full_entry','production_prefix'}
    proof=contract['combined_performance_readback'];data=(ROOT/proof['path']).read_bytes()
    assert digest(data)==proof['sha256'];result=json.loads(data)
    assert result['status']=='completed' and result['actual_network_measured'] is False
    for record in result['layouts'].values():
        assert record['full_integrity_retained'] and record['all_rows_read_twice_and_match_fixture']
        assert len(record['results'])==4 and len({r['complete_row_digest'] for r in record['results']})==1
    # Exact new classes must be the same bytes used in the qualified profile.
    for name in ('sequential_sha_pages_candidate.py','window_admission_page_cache_candidate.py'):
        assert result['source_pins'][name]==digest((HERE/name).read_bytes())


def authorized_contract():
    if not __debug__:raise RuntimeError('entry requires normal Python')
    if not AUTHORIZATION.is_file():
        raise PermissionError('new explicit approval for exact clustered-SHA retry is pending; no network accessed')
    authorization=json.loads(AUTHORIZATION.read_bytes());raw=CONTRACT.read_bytes()
    if not (authorization.get('approved_retry') is True
        and authorization.get('authorization_kind')=='explicit_user_reply_for_exact_clustered_sha_attempt'
        and isinstance(authorization.get('user_reply'),str) and authorization['user_reply'].strip()
        and authorization.get('contract_sha256')==digest(raw)
        and authorization.get('launcher_sha256')==digest(Path(__file__).read_bytes())):
        raise PermissionError('exact new contract/launcher authorization required; historical112approval is consumed')
    contract=json.loads(raw);verify_contract(contract)
    return contract,authorization


def main():
    contract, authorization = authorized_contract()
    receipt = HERE/'real-virtual-storage-clustered-sha-candidate-launch-20261016.json'
    assert not receipt.exists(), 'preserve prior attempt'
    from clearml import Task
    from clearml.backend_api.session import Session
    binding = Path(contract['binding_path']).read_bytes()
    assert digest(binding) == contract['binding_file_sha256']
    assert digest(canonical(json.loads(binding))) == contract['binding_canonical_sha256']
    task = Task.get_task(task_id=contract['task_id'])
    coverage = json.loads((HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes())
    assert str(task.status) == 'completed'
    assert digest(task.data.script.diff.encode()) == coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256'] == coverage['recipe_sha256']
    artifact = task.artifacts['replay-rank2']
    assert (artifact.hash, artifact.size) == (contract['archive_sha256'], contract['archive_bytes'])
    job, supervisor, deploy = programs()
    files = {'job.py':job.encode(),'supervisor.py':supervisor.encode(),
        'binding.json':binding,'reviewed-candidate-contract.json':CONTRACT.read_bytes()}
    files.update({name:(ROOT/name).read_bytes() for name in contract['candidate_sources']})
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name] = (HERE/name).read_bytes()
    pins = {name:digest(raw) for name,raw in files.items()}
    token = Session().token
    payload = {'root':REMOTE,'code_root':original.CODE_ROOT,'contract':contract,
        'contract_sha256':digest(CONTRACT.read_bytes()),
        'launcher_sha256':digest(Path(__file__).read_bytes()),
        'retry_authorization':authorization,'source_pins':pins,
        'guard_sha256':digest((HERE/'exact_container_wall_guard.py').read_bytes()),
        'request':{'url':artifact.url,'token':token,'source_pins':pins},
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':pins[name]} for name,raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],
        input=json.dumps(payload),capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout.replace(token,'[REDACTED]'),
        'stderr':run.stderr.replace(token,'[REDACTED]'),'source_pins':pins,'remote_root':REMOTE,
        'contract_sha256':payload['contract_sha256'],'launcher_sha256':payload['launcher_sha256'],
        'scientific_acceptance':False,'full_teacher_target_acceptance':False}
    with receipt.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
