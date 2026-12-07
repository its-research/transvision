"""Injected gate for a NEW teacher only, after ordinary runtime/input admission.

It neither stops nor restarts another task. Full production is reached only
when paired real-event parity and independent target/trajectory reports pass.
"""
def admit_and_install_combined_storage(task, base, plan):
    import subprocess
    import shutil
    from pathlib import PurePosixPath
    spec = plan['combined_storage_gate']
    assert spec['sequence'] == '0000' and spec['events'] == 8
    assert spec['target_atol'] == spec['target_rtol'] == 1e-8
    assert spec['full_teacher_acceptance'] is False
    assert plan['world_size'] == 4 and plan['seed'] == 3407
    gate = base / 'combined-storage-admission'
    gate.mkdir(exist_ok=False)
    archive = gate / 'inputs.tar.gz'
    task.reload(); artifact = task.artifacts['combined-storage-gate-inputs']
    assert artifact.hash == spec['bundle_sha256'] and artifact.size == spec['bundle_bytes']
    total, digest = 0, hashlib.sha256()
    with requests.get(routed_url(artifact.url), headers=Session().add_auth_headers({'Accept-Encoding':'identity'}), stream=True, allow_redirects=False, timeout=(15,120)) as response:
        response.raise_for_status(); response.raw.decode_content=False
        with archive.open('xb') as out:
            for block in iter(lambda:response.raw.read(1024**2), b''):
                total += len(block); assert total <= spec['bundle_bytes']; digest.update(block); out.write(block)
    assert total == spec['bundle_bytes'] and digest.hexdigest() == spec['bundle_sha256']
    source = gate / 'inputs'
    source.mkdir()
    seen=set()
    with tarfile.open(archive) as tar:
        for member in tar:
            name=member.name; relative=PurePosixPath(name)
            assert member.isfile() and not relative.is_absolute() and '..' not in relative.parts
            assert name not in seen and name in spec['members']; seen.add(name)
            expected=spec['members'][name]; assert member.size==expected['bytes']
            target=source/name;target.parent.mkdir(parents=True,exist_ok=True)
            data=tar.extractfile(member).read();assert len(data)==expected['bytes'] and hashlib.sha256(data).hexdigest()==expected['sha256']
            with target.open('xb') as out:out.write(data)
    assert seen == set(spec['members'])
    root=source/'teacher-combined-storage-candidate-20261021'
    binding=json.loads((root/'full-runtime-source-binding.json').read_text())
    assert sha(root/'full-runtime-source-binding.json')==spec['source_binding_sha256']
    changed=[r for r in binding['files'] if r['candidate_sha256']!=r['original_sha256']]
    assert {r['path'] for r in changed}==set(spec['changed_sources']) and len(changed)==3
    for row in binding['files']:
        assert sha(base/'source'/row['path'])==row['original_sha256']
        for variant in ('original','candidate'):
            assert sha(root/('runtime-'+variant)/row['path'])==row[variant+'_sha256']
    original=gate/'original';candidate=gate/'candidate'
    common=['--prepared-inputs',str(base),'--sequence','0000','--events','8','--expected-gpu-uuid',plan['admitted_GPU_UUIDs'][0]]
    gpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['admitted_GPU_UUIDs'][0],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    cpu_env=dict(gpu_env,CUDA_VISIBLE_DEVICES='')
    parity=gate/'paired-parity.json';targets=gate/'independent-targets.json'
    report=None
    try:
        for variant,out in [('original',original),('candidate',candidate)]:
            subprocess.run([sys.executable,str(root/'run_event_comparison_side.py'),'--variant',variant,'--output',str(out),*common],env=gpu_env,check=True)
        subprocess.run([sys.executable,str(root/'compare_event_outputs.py'),'--original',str(original),'--candidate',str(candidate),'--report',str(parity)],env=cpu_env,check=True)
        subprocess.run([sys.executable,str(root/'authorized-replacement/verify_prefix_targets.py'),'--original',str(original),'--candidate',str(candidate),'--comparison',str(parity),'--events-asset',str(base/'events.json'),'--frozen-plan',str(source/'teacher-authorized-restart-20261011/four-A100-compact-20261020/plan-candidate.json'),'--output',str(targets)],env=cpu_env,check=True)
        exact=json.loads(parity.read_text());independent=json.loads(targets.read_text())
        assert exact['prefix_parity_passed'] and independent['independent_target_recomputation_passed'] and independent['independent_trajectory_passed']
        assert exact['events']==independent['events']==8
        assert independent['atol']==independent['rtol']==1e-8
        assert not independent['full46_teacher_accepted']
        report=dict(paired_parity_sha256=sha(parity),independent_targets_sha256=sha(targets),paired_prefix_passed=True,full46_teacher_accepted=False,source_binding_sha256=spec['source_binding_sha256'])
        write(gate/'gate-result.json',report)
    finally:
        # Persist success OR failed comparison output; never clean these originals.
        preserved=base/'replay-rank-admission.tar.gz'
        with tarfile.open(preserved,'w:gz',compresslevel=1) as out:
            out.add(gate,arcname='combined-storage-admission')
        upload_verified_archive(task,'replay-rank-admission',preserved)
    assert report and report['paired_prefix_passed']
    for row in changed:
        target=base/'source'/row['path'];assert sha(target)==row['original_sha256']
        data=(root/'runtime-candidate'/row['path']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['candidate_sha256']
        target.write_bytes(data)
    for row in binding['files']:
        assert sha(base/'source'/row['path'])==row['candidate_sha256']
    source_manifest=base/'exclusive-source-manifest.json'
    old=json.loads(source_manifest.read_text())
    old['combined_storage_optimization']=dict(source_binding_sha256=spec['source_binding_sha256'],changed_sources=spec['changed_sources'],gate=report,original_runtime_bootstrap_sha256=spec['original_runtime_bootstrap_sha256'])
    source_manifest.write_bytes(canonical(old)+b'\n')
    # Recheck the unchanged original disk/CPU admission after comparison material.
    observe_storage_runtime(task,base,plan,'optimized-gate-passed-before-full46')
    print(json.dumps(dict(phase='combined_storage_admission_passed_start_full46',**report)),flush=True)
