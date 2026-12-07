"""Linux pre-dispatch input audit using original frozen functions.

No model/oracle execution, Task creation, download or upload. This component
does not grant execution, establish live resource admission, or replace actual
0087 qualification and legacy registration preservation.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile

DRIVER='5adf8183ae88d825f8ddd227c40d6d7d9d87ab46fc300872328811b08d772103'
CLOSURE='42c1bd27f6166f472a641a0f28273c2c428455c602cd51bb8c4ecda5bebfe9c2'
MANIFEST='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
PACKAGE='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
INVENTORY='7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688'

def digest(path):
    path=Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
    before=path.stat();h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024**2),b''):h.update(block)
    after=path.stat()
    fields=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert fields(before)==fields(after)
    return h.hexdigest()

def load(name,path,pin):
    path=Path(path).absolute();assert digest(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def pending_rows(data,sealed):
    all_rows={row['sequence_id']:row for row in data['rows']}
    assert len(all_rows)==len(data['rows'])==46
    assert type(sealed) is list and len(sealed)==len(set(sealed))
    assert '0087' in sealed and set(sealed)<=set(all_rows)
    rows=[row for row in data['rows'] if row['sequence_id'] not in sealed]
    assert 0<len(rows)<=45
    return rows

def producer_check(settings,producer,runtime):
    """Called in a fresh process; never share producer-specific module globals."""
    driver=load('_staged_fresh_single_pass_driver',
                Path(settings['driver_directory'])/'run_mixed_teacher_single_pass.py',DRIVER)
    driver.source_lock(settings['source_lock'],CLOSURE,settings['base_entry_root'])
    base=driver.load_base(settings['base_entry_root'])
    data=base.read_manifest(Path(settings['manifest']),MANIFEST)
    package=Path(settings['runtime_package']);assert digest(package)==PACKAGE
    runtime=Path(runtime)
    expectation=base.stage_frozen_runtime(package,runtime,data['source_bindings'],producer)
    assert expectation==data['source_expectation_sha256_by_producer'][producer]
    entry=base.load_entry(runtime,expectation)
    factors=load('_staged_original_factors',runtime/'portable_sequence_factors_candidate.py',entry.FACTOR_ENTRY_SHA)
    from relocated_references import RelocatedReferences
    inventory=runtime/'target-reference-transport-inventory-20261021.json'
    assert digest(inventory)==INVENTORY
    relocation=RelocatedReferences(Path(settings['reference_bundle']),inventory,INVENTORY)
    references=factors.load_references(data['published_plan'],relocation=relocation)
    factors.verify_reference_files(references,data['published_plan'],relocation=relocation)
    return dict(producer=producer,source_expectation_SHA256=expectation,
                original_runtime_and_reference_checks_passed=True,
                factor_source_SHA256=entry.FACTOR_ENTRY_SHA,
                fresh_process_for_each_producer=True,numeric_or_model_execution=False)

def audit(settings,output):
    assert sys.platform=='linux' and not sys.flags.optimize
    assert settings['source_lock_sha256']==CLOSURE and settings['manifest_sha256']==MANIFEST
    driver_directory=Path(settings['driver_directory']).absolute()
    base_root=Path(settings['base_entry_root']).absolute()
    manifest=Path(settings['manifest']).absolute()
    assert manifest.parent==base_root and digest(manifest)==MANIFEST
    driver=load('_staged_original_single_pass_driver',driver_directory/'run_mixed_teacher_single_pass.py',DRIVER)
    closure=driver.source_lock(settings['source_lock'],CLOSURE,base_root)
    base=driver.load_base(base_root)
    data=base.read_manifest(manifest,MANIFEST)
    rows=pending_rows(data,settings['sealed_legacy_sequences'])
    package=Path(settings['runtime_package']).absolute();assert digest(package)==PACKAGE
    # Derive unpacked bytes from verified original runtime members, not a caller
    # estimate or invented cleanup credit. Extraction below verifies every SHA.
    expected=data['source_bindings']['frozen_runtime_files'];sizes={}
    with tarfile.open(package,'r|gz') as archive:
        for member in archive:
            if member.isfile() and member.name.startswith('runtime/'):
                assert member.name in expected and member.name not in sizes
                assert member.size>=0;sizes[member.name]=member.size
    assert set(sizes)==set(expected)
    destination=Path(output).absolute()
    assert destination.parent.is_dir() and not destination.exists()
    assert not any(p.is_symlink() for p in (destination,*destination.parents))
    destination.mkdir()
    verified=[]
    try:
        for row in rows:
            path=Path(settings['archive_root'])/row['source_task']/(row['artifact']+'.tar.gz')
            assert path.stat().st_size==row['archive_bytes'] and digest(path)==row['archive_sha256']
            verified.append(dict(sequence_id=row['sequence_id'],path=str(path),
                                 bytes=row['archive_bytes'],sha256=row['archive_sha256']))
        producers=sorted({row['source_task'] for row in rows})
        source_checks=[]
        for ordinal,producer in enumerate(producers):
            runtime=destination/('producer-runtime-'+str(ordinal))
            code=('import contextlib,importlib.util,json,sys;from pathlib import Path;'
                  'p=json.load(sys.stdin);'
                  's=importlib.util.spec_from_file_location("_fresh_staged_input_audit",p["source"]);'
                  'm=importlib.util.module_from_spec(s);s.loader.exec_module(m);'
                  'assert m.digest(p["source"])==p["source_SHA256"];'
                  '\nwith contextlib.redirect_stdout(sys.stderr):'
                  '\n result=m.producer_check(p["settings"],p["producer"],p["runtime"])'
                  '\nprint(json.dumps(result))')
            run=subprocess.run([sys.executable,'-B','-c',code],text=True,capture_output=True,
                input=json.dumps(dict(source=str(Path(__file__).absolute()),source_SHA256=digest(__file__),
                                      settings=settings,producer=producer,runtime=str(runtime))))
            (destination/('producer-'+str(ordinal)+'.stdout.log')).write_text(run.stdout)
            (destination/('producer-'+str(ordinal)+'.stderr.log')).write_text(run.stderr)
            assert run.returncode==0, 'producer input check failed; preserve, never retry'
            checked=json.loads(run.stdout)
            assert checked['producer']==producer and checked['fresh_process_for_each_producer'] is True
            source_checks.append(checked)
        assert driver.source_lock(settings['source_lock'],CLOSURE,base_root)==closure
        assert digest(manifest)==MANIFEST and digest(package)==PACKAGE
        for row in verified:assert digest(row['path'])==row['sha256']
    except BaseException as error:
        with (destination/'failure.json').open('x') as handle:
            json.dump(dict(failure_type=type(error).__name__,automatic_retry=False,
                           verified_archives=verified,partial_outputs_preserved=True),handle)
        raise
    result=dict(kind='teacher_single_pass_staged_original_inputs_audit_v1',
        manifest_SHA256=MANIFEST,source_closure_SHA256=CLOSURE,runtime_package_SHA256=PACKAGE,
        pending_sequences=[r['sequence_id'] for r in rows],
        sealed_sequences=settings['sealed_legacy_sequences'],verified_archives=verified,
        runtime_unpacked_bytes=sum(sizes.values()),source_and_reference_checks=source_checks,
        old_reports_or_new0087_qualification_validated_here=False,
        numeric_or_model_execution=False,Task_or_resource_mutation=False,
        independent_live_resource_and_execution_authority_required=True,
        full_teacher_scientific_acceptance=False)
    with (destination/'staged-inputs.json').open('x') as handle:json.dump(result,handle,indent=2)
    return result
