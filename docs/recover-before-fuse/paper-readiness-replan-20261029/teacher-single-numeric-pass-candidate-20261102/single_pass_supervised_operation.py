"""One source-locked sequence operation for an independently admitted bootstrap.

The caller owns concrete execution authority and physical/shared-resource gates.
Import and command preparation do not execute a child or qualify resources.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

DRIVER='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
SUPERVISOR='6dd763ec75119df1544a9f9f85238258d03dafcfb5224a3aeedd2f3376973eca'
INVENTORY='523a7984e193bbe084491549bcd5cc4cd266393c81a8dfd1f7871a494b46e5dc'
MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def fixed(path,pin):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    assert sha(path)==pin
    return path


def command(settings,row):
    assert platform.system()=='Linux' and not sys.flags.optimize
    assert settings['kind']=='teacher_single_pass_operation_settings_v1'
    assert settings['manifest_sha256']==MANIFEST
    manifest=fixed(settings['manifest'],MANIFEST)
    data=json.loads(manifest.read_bytes())
    selected=[r for r in data['rows'] if r['sequence_id']==row['sequence_id']]
    assert len(selected)==1 and selected[0]==row
    assert type(row['sequence_id']) is str and len(row['sequence_id'])==4
    assert row['sequence_id'].isascii() and row['sequence_id'].isdigit()
    assert row['sequence_id'] not in settings['sealed_legacy_sequences']
    driver_directory=Path(settings['driver_directory']).absolute()
    fixed(driver_directory/'run_mixed_teacher_single_pass.py',DRIVER)
    supervisor=fixed(driver_directory/'supervise_single_pass_sequence.py',SUPERVISOR)
    fixed(settings['source_lock'],settings['source_lock_sha256'])
    fixed(settings['resource_admission'],settings['resource_admission_sha256'])
    assert manifest.parent==Path(settings['base_entry_root']).absolute()
    root=Path(settings['attempt_root']).absolute()
    assert root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents))
    attempt=root/row['sequence_id']
    assert not attempt.exists() and not attempt.is_symlink()
    assert not (root/(row['sequence_id']+'-operation-request.json')).exists()
    values={
        'manifest':str(manifest), 'manifest-sha256':MANIFEST,
        'source-lock':str(Path(settings['source_lock']).absolute()),
        'source-lock-sha256':settings['source_lock_sha256'],
        'resource-admission':str(Path(settings['resource_admission']).absolute()),
        'resource-admission-sha256':settings['resource_admission_sha256'],
        'base-entry-root':str(Path(settings['base_entry_root']).absolute()),
        'runtime-package':str(Path(settings['runtime_package']).absolute()),
        'reference-bundle':str(Path(settings['reference_bundle']).absolute()),
        'archive-root':str(Path(settings['archive_root']).absolute()),
        'sequence':row['sequence_id'], 'output':str(attempt/'sequence-output'),
    }
    args=[sys.executable,'-B',str(supervisor),'--driver-directory',str(driver_directory),
          '--attempt',str(attempt),'--sequence',row['sequence_id'],'--']
    for flag,value in values.items():args+=['--'+flag,value]
    # The manifest supplies production rank. Width/worker-slot never overrides it.
    assert '--rank' not in args
    return attempt,args


def execute(settings,row):
    # This caller-owned state is a precondition, not an authorization verifier.
    # The concrete outer bootstrap must independently establish and source-bind it.
    assert settings['outer_admission_and_execution_authority_verified'] is True
    attempt,args=command(settings,row)
    request=Path(settings['attempt_root'])/(row['sequence_id']+'-operation-request.json')
    with request.open('x') as handle:
        json.dump(dict(sequence_id=row['sequence_id'],supervisor_SHA256=SUPERVISOR,
                       driver_SHA256=DRIVER,automatic_retry=False),handle)
    started=time.monotonic()
    try:
        run=subprocess.run(args,capture_output=True,text=True)
    except BaseException as error:
        with (attempt.parent/(row['sequence_id']+'-operation-failure.json')).open('x') as handle:
            json.dump(dict(failure_type=type(error).__name__,child_terminal_unknown=True,
                           automatic_retry=False,partial_outputs_preserved=True),handle)
        raise
    receipt=dict(sequence_id=row['sequence_id'],supervisor_exit_code=run.returncode,
                 operation_wall_seconds=time.monotonic()-started,stdout=run.stdout,stderr=run.stderr,
                 automatic_retry=False,existing_tasks_modified=False)
    path=Path(settings['attempt_root'])/(row['sequence_id']+'-operation.json')
    with path.open('x') as handle:json.dump(receipt,handle,indent=2,allow_nan=False)
    assert run.returncode==0, 'supervisor failed; preserve child and inspect, never retry'
    source=fixed(Path(__file__).resolve().parent/'single_pass_artifact_inventory.py',INVENTORY)
    spec=importlib.util.spec_from_file_location('original_single_pass_artifact_inventory',source)
    inventory=importlib.util.module_from_spec(spec);spec.loader.exec_module(inventory)
    result=inventory.build(attempt,settings['resource_admission'],settings['source_lock'],row['sequence_id'],
        admission_sha256=settings['resource_admission_sha256'],closure_sha256=settings['source_lock_sha256'])
    with (attempt/'publication-inventory.json').open('x') as handle:json.dump(result,handle,indent=2,allow_nan=False)
    return dict(sequence_id=row['sequence_id'],attempt=str(attempt),inventory=result,
                operation_wall_seconds=receipt['operation_wall_seconds'],
                actual_upload_performed=False,full_teacher_scientific_acceptance=False)
