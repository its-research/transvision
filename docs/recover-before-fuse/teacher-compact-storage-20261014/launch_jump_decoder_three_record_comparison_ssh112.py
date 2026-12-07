"""Bounded read-only decoder comparison; never retries the full sequence."""
import base64
import hashlib
import json
import shlex
import subprocess
import launch_jump_json_three_record_comparison_ssh112 as baseline


def sources():
    job = (baseline.HERE / 'profile_three_retained_teacher_records.py').read_text()
    changes = {
        'import cProfile': 'import cProfile\nimport subprocess\nfrom contextlib import nullcontext\nfrom frozen_jump_json_decoder_candidate import bind_jump_json_decoder',
        'with cached.open_existing(DB,DB_SHA) as db:':
            "with cached.open_existing(DB,DB_SHA) as db, (bind_jump_json_decoder(numeric.tree_module,manifest['files'][str(Path(numeric.tree_module.__file__).relative_to(R))]['sha256']) if request['metadata_cache'] else nullcontext()):",
        "'charged_steps':result['charged_steps']})": "'charged_steps':result['charged_steps'],'frozen_result':result})",
        "result=profiler.runcall(numeric.verify_candidate,record,training['causal_search_context'],config,witness)":
            "result=numeric.verify_candidate(record,training['causal_search_context'],config,witness)",
        'stats=pstats.Stats(profiler).stats': 'stats={}',
        'seconds_with_profile': 'seconds_plain',
        'profiler overhead included': 'no profiler; bounded ordered diagnostic pair only',
        "contract=json.loads((Path('/job')/'numeric-contract.json').read_bytes())":
            "subprocess.check_call([sys.executable,'/job/control.py'])\n    contract=json.loads((Path('/job')/'numeric-contract.json').read_bytes())",
        "'cache_info':cache,": "'cache_info':cache,'persistent_decoded_metadata_cache':False,'total_transport_cache_cap_bytes':64*1024**2,",
    }
    for before, after in changes.items():
        assert job.count(before) == 1, before
        job = job.replace(before, after)
    compile(job, 'decoder_comparison', 'exec')
    harness = baseline.HARNESS
    harness = harness.replace("assert reports[1]['metadata_cache_info']['hits']>0", 'assert reports[1][\'persistent_decoded_metadata_cache\'] is False')
    harness = harness.replace("'metadata_cache_info':reports[1]['metadata_cache_info'],", "'persistent_decoded_metadata_cache':False,'Linux_differential_controls_per_mode':6,")
    harness = harness.replace('seconds_with_profile', 'seconds_plain').replace("'profile_seconds':", "'plain_seconds':")
    files = {'job.py': job.encode(), 'harness.py': harness.encode(),
        'control.py': (baseline.HERE / 'check_frozen_jump_json_decoder_candidate.py').read_bytes(),
        'numeric-contract.json': (baseline.HERE / 'sequence0010-cached-numeric-candidate-contract-20261015.json').read_bytes(),
        'oracle-sources.json': (baseline.HERE / 'original-oracle-container-probe-files.json').read_bytes(),
        'frozen_jump_json_decoder_candidate.py': (baseline.ROOT / 'tools/event_track_v2x/frozen_jump_json_decoder_candidate.py').read_bytes()}
    for name in ('guard_first_container_supervisor_candidate.py', 'exact_container_wall_guard.py'):
        files[name] = (baseline.HERE / name).read_bytes()
    return files


if __name__ == '__main__':
    out = baseline.HERE / 'jump-decoder-three-record-comparison-launch-v2-20261015.json'
    assert not out.exists()
    files = sources()
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    files['source-pins.json'] = json.dumps(pins).encode()
    deploy = baseline.lifecycle.DEPLOY.replace('assert 2 not in occupied', 'assert 1 not in occupied').replace('CPU2 task', 'CPU1 task').replace("'real_inputs_mounted':False", "'real_inputs_mounted':True")
    value = {'root': '/home/lbin/rbf-jump-decoder-three-record-comparison-v2-20261015',
        'files': {name: {'data': base64.b64encode(raw).decode(), 'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in files.items()}}
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'lbin@10.100.35.112', 'python3 -u -c ' + shlex.quote(deploy)],
        input=json.dumps(value), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
        'source_pins': pins, 'actual_retained_inputs_mounted_read_only': True,
        'per_mode_resources': '1CPU/2GiB/zeroSwap/60s/CUDAoff/networknone',
        'persistent_decoded_metadata_cache': False, 'profiler_enabled': False,
        'full_failed_sequence_retried': False, 'scientific_acceptance': False}
    with out.open('x') as f:
        json.dump(record, f, indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
