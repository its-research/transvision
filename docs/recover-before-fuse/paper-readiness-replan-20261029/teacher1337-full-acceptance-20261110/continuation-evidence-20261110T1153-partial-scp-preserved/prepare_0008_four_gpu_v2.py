"""Prepare frozen0008 ClearML entry bytes; no publication or teacher execution."""
from pathlib import Path
import ast
import base64
import datetime
import hashlib
import importlib.util
import json
import sys
import tarfile

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
PINS = {
    'shared_source_admission.py':'e6c522d222551e2424dfaa56b700046f6a38a3a059e57b44cc1a33b823121bd5',
    'verify_registered_source_seven.py':'4ab0cab30a0112ae488969925d515b39a2137d589545410c0c8aac6812847f7e',
    'verify_0008_numerical_reports.py':'849d2daa431c666d894a7a17b27db0fa49bd37964e1c572b2f4cb4baa694ecba',
    'original-source-and-capacity-inputs.json':'fe11901ff4b568055763ff5b7cef2ef390bc9c98cde5eb981c1604daef8a0f36',
    'restrict_numerical_child.py':'52ca1b43018141e084d56a2f9508f7e9ef23c7b0c9947492c5a3539aa349edd1',
    'postcheck_original_rank6_completed.py':'61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    source = Path('/home/lbin/rbf-approved0094-Linux-collection-preparation-20261106/postcheck_original_rank6_completed.py')
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[source.name]
    target = ROOT / source.name
    if target.exists():
        assert target.read_bytes() == raw
    else:
        with target.open('xb') as stream:
            stream.write(raw)
    sources = {}
    for name, pin in PINS.items():
        raw = (ROOT / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin
        if name.endswith('.py'):
            compile(raw,name,'exec')
        sources[name] = dict(bytes=len(raw),sha256=pin,base64=base64.b64encode(raw).decode())
    profile = json.loads((ROOT/'four-gpu-route-plan-5090.json').read_bytes())['profile']
    source_proof = json.loads((ROOT/'5090-cache-mount-source-proof.json').read_bytes())
    assert source_proof['task_id'] == '9066962d26bb4b3d84cb1fb60594baa5'
    assert source_proof['task_status'] == 'completed'
    assert source_proof['cache_bind_sources_observed_in_task_logs'] == ['/home/ai-admin/.clearml/cache']
    isolation = ROOT/'four-gpu-route-readback-5090-once'
    readback = json.loads((isolation/'readback-proof.json').read_bytes())
    assert readback['all_registered_artifacts_full_SHA_read_back_on112'] is True
    for name,pin in readback['files'].items():
        assert (isolation/name).stat().st_size == pin['bytes'] and sha(isolation/name) == pin['sha256']
    report = json.loads((isolation/'report.json').read_bytes())
    assert report['status'] == 'synthetic_child_isolation_passed' and report['actual_probe_parent_exit_code'] == 0
    assert report['restrictions']['landlock_abi'] >= 3 and report['proof']['actual_child_returncode'] == 0
    entry = (ROOT/'sequence0008_four_gpu_entry_v2.template.py').read_text()
    assert entry.count('__SOURCES_JSON__') == entry.count('__PROFILE_JSON__') == 1
    entry = entry.replace('__SOURCES_JSON__',repr(sources)).replace('__PROFILE_JSON__',repr(profile)).encode()
    compile(entry,'sequence0008_four_gpu_entry_v2.py','exec')
    entry_path = ROOT/'sequence0008_four_gpu_entry_v2.py'
    if entry_path.exists():
        assert entry_path.read_bytes() == entry, 'Preserve the unpublished entry; changed bytes require a new preparation'
    else:
        with entry_path.open('xb') as stream:
            stream.write(entry)
    overlay_path = Path('/home/lbin/rbf0008-A100-optimized-bundle-preparation-20261109/run_0008_ordered_overlay.py')
    assert sha(overlay_path) == '3828fcd73981a72bdfd034d7db4de3cdf9b96dbfa9c91f0450c5a346c2c5bc55'
    spec = importlib.util.spec_from_file_location('existing_source_bound_ordered_overlay',overlay_path)
    overlay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(overlay)
    with tarfile.open('/home/lbin/rbf0008-A100-package-preparation-20261109/original19-once/sequence0008-original-payload.tar','r:') as tar:
        raw = tar.extractfile('run_first0008_complete_cache_candidate.py').read()
        preflight_raw = tar.extractfile('preflight_first0008_complete_cache_candidate.py').read()
    assert hashlib.sha256(raw).hexdigest() == overlay.RUNNER_SHA
    overlay.overlay_execute(raw)
    original = ast.parse(raw)
    assert not [n for n in ast.walk(original) if isinstance(n,ast.Import) and any(a.name=='torch' for a in n.names)]
    assert raw.count(b"assert 'torch' not in sys.modules") == 2
    assert hashlib.sha256(preflight_raw).hexdigest() == '92dd26f99ef96fded398fe7c70530725b8c2e489037d93e61e241643737e353f'
    assert preflight_raw.count(b"assert 'torch' not in sys.modules") == 1
    binding = dict(manifest_SHA256='3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685',
                   contract_SHA256='1a02c2b942c6b722b0376fb2b0d1552691ae94c85434f655d4d4b80179fe8c46',
                   original_runner_SHA256=overlay.RUNNER_SHA, ordered_overlay_SHA256=sha(overlay_path),
                   original_driver_call_reverse_AST_equal=True)
    plan = dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0008',seed=1337,
                entry=str(entry_path),entry_bytes=len(entry),entry_SHA256=sha(entry_path),
                source_binding=binding, helper_SHA256=PINS,
                physical_gate=str(ROOT/'frozen_physical_gate_5090.py'),
                physical_gate_SHA256=sha(ROOT/'frozen_physical_gate_5090.py'),
                profile=profile,queue='5a84454c072349069e7b61af38637c6d',
                image='gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',
                API='http://10.100.35.118:8008',destination='http://10.100.34.118:8081',
                host_output_parent='/home/ai-admin/.clearml/cache',host_output_prefix='rbf1337-0008-output-',
                cache_mount_source_proof_SHA256=sha(ROOT/'5090-cache-mount-source-proof.json'),
                actual_prior_index24_and_external_closure_required=True,
                current_full_registered_archive_and_seven_member_SHA_required=True,
                original_Mac_files_current_SHA_not_claimed_by_registered_archive_readback=True,
                full_output_plus_failure_scratch_archive_capacity_required=True,
                actual_new_namespace_and_preflight_under_restrictions_required=True,
                CUDA_disabled=False,CPU_RAM_affinity_BLAS_limits_added=False,
                A100_GPU_type_routing_replaced_by_actual_5090_identity=True,
                original_numpy_runner_requires_torch_not_imported=True,
                automatic_retry=False,new_Task_created=False,numerical_execution=False,full46_accepted=False)
    save(ROOT/'0008-four-gpu-preparation-v2.json',plan)
    print(json.dumps(dict(entry_bytes=len(entry),entry_SHA256=plan['entry_SHA256'],
         original_driver_call_reverse_AST_equal=True,original_six_and_factor_code_unchanged=True,
         no_Task_created=True,numerical_execution=False,real_index24_required=True)))


if __name__ == '__main__':
    main()
