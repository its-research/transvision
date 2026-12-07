"""ClearML full-output CPU entry after separate successful input admission.

No task submission or retry occurs here. Restore exact registered inputs, check
fresh shared resources, run all factors before any semantics, and preserve all
reports on failure. Resource floors are admission conditions, not process caps.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'

import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys

PREFLIGHT_SHA='83a970315baa10c923326fb5a4688cc330db3cafc5672d20d7e9d6bf393f10e3'
WORKER='10.100.34.18-A100:gpu4,5,6,7'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require_admission(proof,job):
    assert proof['input_runtime_admission_passed'] is True
    assert not proof.get('failed_stage')
    assert proof['plan']['source_sha256']==PREFLIGHT_SHA
    assert proof['plan']['cache_archive']==job['plan']['cache_archive']
    assert set(proof['plan']['expected_GPU_UUIDs'])==set(job['plan']['threaded_optimization']['expected_GPU_UUIDs'])
    workers=proof['input_workers']
    assert len(workers)==4 and {r['rank'] for r in workers}==set(range(4))
    assert len({r['PID'] for r in workers})==4
    for row in workers:
        binding=row['input_binding']
        assert binding==proof['plan']['expected_binding']
        assert binding['checkpoint_sha256']==job['plan']['checkpoint']['sha256']
        assert binding['schedule_sha256']==job['plan']['events']['sha256']
        assert binding['final_model_sha256']==job['plan']['final_refit_model_sha256']
        assert binding['cache_manifest_sha256']==job['plan']['cache_manifest']['sha256']
        assert binding['seed']==2027 and binding['rows']==225177
    phases=proof['phases']
    assert phases['source-restore']['full_byte_readback'] is True
    assert all(phases[k]['all_archive_and_member_bytes_verified'] is True for k in ('cache-restore','sidecar-restore'))
    assert phases['cache-restore']['members']+phases['sidecar-restore']['members']==32692
    return sum(row['max_RSS_bytes'] for row in workers)


def main():
    from clearml import Task
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Independent-CPU',
                   task_name='recovery2027 full46 independent streamed CPU outputs',
                   reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False)
    plan=json.loads(task.get_parameters()['General/plan'])
    assert platform.system()=='Linux' and platform.machine()=='x86_64'
    assert os.environ.get('CLEARML_WORKER_ID')==WORKER
    assert sha(task.data.script.diff.encode())==plan['runner_sha256']
    admission_task=Task.get_task(task_id=plan['input_admission_task'])
    assert str(admission_task.status)=='completed'
    assert admission_task.data.to_dict()['container']==task.data.to_dict()['container']
    helper_source=admission_task.data.script.diff.encode()
    assert sha(helper_source)==PREFLIGHT_SHA
    root=Path('/opt/rbf-full46-independent-CPU-20261021')
    assert not root.exists() and not any(p.is_symlink() for p in (root,*root.parents))
    root.mkdir()
    helper_path=root/'admitted_input_reader.py';helper_path.write_bytes(helper_source)
    spec=importlib.util.spec_from_file_location('_admitted_full46_CPU_input_reader',helper_path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    report=dict(task_id=task.id,input_admission_task=admission_task.id,scientific_acceptance=False)
    stage='admission-binding'
    def save():
        (root/'entry-report.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        proof_raw=helper.small_asset(admission_task.id,'input-runtime-admission',plan['input_admission_artifact'])
        proof=json.loads(proof_raw)
        job_raw=helper.small_asset(task.id,'full-output-job',plan['job_artifact'])
        envelope=json.loads(job_raw);job=envelope['job']
        observed_input_RSS=require_admission(proof,job)
        assert proof['task_id']==admission_task.id
        scratch=sum(max(d['bytes'] for d in r['databases'].values()) for r in job['member_index']['ranks'])
        assert scratch==envelope['preparation']['four_process_database_scratch_bytes']
        assert plan['minimum_available_memory_bytes']>=scratch+observed_input_RSS
        assert plan['free_filesystem_reserve_bytes']>=8*1024**3
        import numpy,torch
        assert not torch.cuda.is_available() and torch.cuda.device_count()==0
        assert dict(python=platform.python_version(),torch=str(torch.__version__),numpy=numpy.__version__,CUDA_available=False)==proof['runtime']
        visible={line.strip() for line in helper.subprocess.check_output(
            ['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=30).splitlines() if line.strip()}
        assert visible==set(job['plan']['threaded_optimization']['expected_GPU_UUIDs'])
        processes=helper.subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name',
                                                '--format=csv,noheader'],text=True,timeout=30)
        assert not [line for line in processes.splitlines() if line.split(',')[0].strip() in visible]
        report.update(resources_before=helper.snapshot(root),input_admission_sha256=sha(proof_raw),
                      job_sha256=sha(job_raw),database_scratch_bytes=scratch,
                      memory_floor_scope='Empirical admission floor; no process hard cap or mathematical workload upper bound')
        teacher_reserve=helper.TEACHER_FREE if str(Task.get_task(task_id=helper.TEACHER).status)=='in_progress' else 0
        def resources(additional_input_bytes):
            value=helper.snapshot(root)
            assert value['meminfo']['MemAvailable']>=plan['minimum_available_memory_bytes']
            assert len(value['CPU_affinity'])>=8
            assert value['disk_free_bytes']>teacher_reserve+scratch+plan['free_filesystem_reserve_bytes']+additional_input_bytes
            return value
        prep=envelope['preparation']
        resources(prep['restored_inputs_bytes']+prep['forward_input_bytes']+prep['source_bytes'])
        stage='source-and-input-restore'
        assets=proof['plan']['assets']
        source_manifest_raw=helper.small_asset(admission_task.id,'source-manifest',assets['source-manifest'])
        assert sha(source_manifest_raw)==prep['source_manifest_sha256']
        source_manifest=json.loads(source_manifest_raw)
        assert {r['original_path']:r['sha256'] for r in source_manifest['files']}==job['source_files']
        report['source_restore']=helper.restore_sources(helper.small_asset(admission_task.id,'source-archive',assets['source-archive']),source_manifest)
        sys.path.insert(0,str(helper.HERE))
        from restore_CPU_inputs import restore,cache_rows,sidecar_rows
        preparation_raw=helper.small_asset(admission_task.id,'input-preparation',assets['input-preparation'])
        assert sha(preparation_raw)==prep['input_preparation_sha256']
        preparation=json.loads(preparation_raw)
        members_raw=helper.small_asset(admission_task.id,'input-members',assets['input-members'])
        assert sha(members_raw)==prep['input_manifest_sha256']==preparation['input_manifest_sha256']
        members=json.loads(members_raw)
        assert helper.EVIDENCE.stat().st_dev==root.stat().st_dev
        with helper.artifact_stream(admission_task.id,'input-sidecars',assets['input-sidecars']) as stream:
            report['sidecar_restore']=restore(stream,sidecar_rows(members,preparation),namespace=helper.EVIDENCE,
                archive_bytes=assets['input-sidecars']['bytes'],archive_sha256=assets['input-sidecars']['sha256'])
        cache=job['plan']['cache_archive']
        assert cache==preparation['raw_cache_artifact']
        with helper.artifact_stream(cache['task'],cache['key'],cache) as stream:
            report['cache_restore']=restore(stream,cache_rows(members,preparation),namespace=helper.EVIDENCE,
                archive_bytes=cache['bytes'],archive_sha256=cache['sha256'])
        for target,specification in zip(job['forward_paths'],job['plan']['forward_outputs']):
            path=Path(target)
            assert path.is_relative_to(helper.EVIDENCE/'full46-streamed-CPU-forward-inputs')
            assert not any(p.is_symlink() for p in (path,*path.parents))
            path.parent.mkdir(parents=True,exist_ok=True)
            assert not path.exists()
            partial=path.with_name(path.name+'.partial');checksum=hashlib.sha256();size=0
            with partial.open('xb') as output,helper.artifact_stream(specification['task'],specification['key'],specification) as stream:
                for data in iter(lambda:stream.read(1024**2),b''):
                    size+=len(data);assert size<=specification['bytes'];checksum.update(data);output.write(data)
            assert size==specification['bytes'] and checksum.hexdigest()==specification['sha256']
            partial.rename(path)
        report['resources_after_inputs']=resources(0)
        save();task.upload_artifact('full-output-input-admission',artifact_object=root/'entry-report.json',wait_on_upload=True)
        stage='full-factors-then-full-semantics'
        # Restore only pinned optimized sources and immutable completed reports.
        import io,tarfile
        bundle=helper.small_asset(task.id,'optimized-bundle',plan['optimized_bundle'])
        bundle_root=root/'optimized';bundle_root.mkdir()
        with tarfile.open(fileobj=io.BytesIO(bundle),mode='r:gz') as archive:
            names=set()
            for member in archive:
                assert member.isfile() and member.name in plan['optimized_sources'] and member.name not in names
                names.add(member.name);raw=archive.extractfile(member).read()
                assert sha(raw)==plan['optimized_sources'][member.name]
                (bundle_root/member.name).write_bytes(raw)
            assert names==set(plan['optimized_sources'])
        saved=helper.small_asset(plan['preservation_task'],'preserved-reports',plan['preserved_reports'])
        preserved=root/'preserved';preserved.mkdir()
        with tarfile.open(fileobj=io.BytesIO(saved),mode='r:gz') as archive:
            for member in archive:
                assert member.isfile() and not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                raw=archive.extractfile(member).read()
                if member.name.startswith('verification/semantic-') and member.name.endswith('.json') and '/' not in member.name[len('verification/'):]:
                    (preserved/Path(member.name).name).write_bytes(raw)
        sys.path.insert(0,str(bundle_root))
        import integration
        integration.install(preserved)
        report['optimization']=dict(sources=plan['optimized_sources'],workers=8,rank_order=[2,0,1,3],
            cache_scope='immutable SQL rows only; fresh state arithmetic independently recomputed',
            preserved_reports_sha256=plan['preserved_reports']['sha256'],atol=1e-8,rtol=1e-8)
        from streamed_CPU_pipeline import run
        report['result']=run(job,root/'verification')
        report['resources_after_verification']=helper.snapshot(root)
        task.reload();assert sha(task.data.script.diff.encode())==plan['runner_sha256']
        assert all(sha(Path(path).read_bytes())==pin for path,pin in job['source_files'].items())
        report.update(full_pipeline_returned=True,full_scientific_acceptance=False)
        save()
        task.upload_artifact('full-output-entry-report',artifact_object=root/'entry-report.json',wait_on_upload=True)
        task.upload_artifact('full-factor-report',artifact_object=root/'verification/independent-full-factor-verification.json',wait_on_upload=True)
        task.upload_artifact('full-semantic-coverage',artifact_object=root/'verification/full-semantic-report-coverage.json',wait_on_upload=True)
        task.upload_artifact('verification-reports',artifact_object=root/'verification',wait_on_upload=True)
        task.close()
    except BaseException as error:
        report.update(failed_stage=stage,error_type=type(error).__name__,error=str(error),failed_reports_and_scratch_preserved=True)
        save();task.upload_artifact('full-output-failure',artifact_object=root/'entry-report.json',wait_on_upload=True)
        if (root/'verification').exists():
            task.upload_artifact('verification-failure-reports',artifact_object=root/'verification',wait_on_upload=True)
        raise


if __name__=='__main__':main()
