"""Same three-record exact-output comparison without profiler overhead."""
import base64
import hashlib
import json
import shlex
import subprocess
import launch_jump_json_three_record_comparison_ssh112 as baseline


if __name__=='__main__':
    out=baseline.HERE/'jump-json-plain-three-record-comparison-launch-20261015.json'
    assert not out.exists()
    job=baseline.job_source()
    changes={
        'result=profiler.runcall(numeric.verify_candidate,record,training[\'causal_search_context\'],config,witness)':
            "result=numeric.verify_candidate(record,training['causal_search_context'],config,witness)",
        'stats=pstats.Stats(profiler).stats':'stats={}',
        'seconds_with_profile':'seconds_plain',
        'profiler overhead included':'no profiler; one ordered diagnostic pair, not formal resource measurement',
    }
    for before,after in changes.items():
        assert before in job,before
        job=job.replace(before,after)
    compile(job,'three_record_plain_comparison','exec')
    harness=baseline.HARNESS.replace('seconds_with_profile','seconds_plain').replace("'profile_seconds':","'plain_seconds':")
    files={'job.py':job.encode(),'harness.py':harness.encode(),
        'numeric-contract.json':(baseline.HERE/'sequence0010-cached-numeric-candidate-contract-20261015.json').read_bytes(),
        'oracle-sources.json':(baseline.HERE/'original-oracle-container-probe-files.json').read_bytes(),
        'frozen_jump_json_cache_candidate.py':(baseline.ROOT/'tools/event_track_v2x/frozen_jump_json_cache_candidate.py').read_bytes()}
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):files[name]=(baseline.HERE/name).read_bytes()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()};files['source-pins.json']=json.dumps(pins).encode()
    deploy=baseline.lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 1 not in occupied').replace('CPU2 task','CPU1 task').replace("'real_inputs_mounted':False","'real_inputs_mounted':True")
    value={'root':'/home/lbin/rbf-jump-json-plain-three-record-comparison-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'actual_retained_inputs_mounted_read_only':True,'profiler_enabled':False,
        'full_failed_sequence_retried':False,'scientific_acceptance':False}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
