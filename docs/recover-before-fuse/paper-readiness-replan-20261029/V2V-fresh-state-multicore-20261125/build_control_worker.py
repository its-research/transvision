"""Build a separately bound four-process full-unit0 qualification worker."""
import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    original = (ROOT / 'original-worker.py').read_text()
    payload = {}
    for name in ('parallel_fresh_state.py', 'parallel_qualified_linux_entry.py'):
        body = (ROOT / name).read_bytes()
        compile(body, name, 'exec')
        payload[name] = dict(sha256=hashlib.sha256(body).hexdigest(), base64=base64.b64encode(body).decode())
    historical = ROOT.parents[1] / 'V2V-fresh-state-query-cache-candidate-20261027' / 'full-unit0-control-once/result.json'
    expected = json.loads(historical.read_bytes())['result']
    lines = original.splitlines()
    node = next(n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name == 'run_semantics')
    preflight = next(i for i in range(node.lineno - 1, node.end_lineno)
                     if "'--preflight-only'" in lines[i])
    setup = '\n'.join(lines[node.lineno - 1:preflight + 1])
    continuation = '''
    cpus=len(os.sched_getaffinity(0)); memory=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    cpu_limit=Path('/sys/fs/cgroup/cpu.max')
    if cpu_limit.is_file():
        quota,period=cpu_limit.read_text().split()
        if quota!='max':cpus=min(cpus,int(quota)//int(period))
    limit,current=Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory.current')
    if limit.is_file() and current.is_file() and limit.read_text().strip()!='max':memory=min(memory,int(limit.read_text())-int(current.read_text()))
    assert cpus>=8 and memory>=12*1024**3,(cpus,memory)
    admission=dict(worker=os.environ['CLEARML_WORKER_ID'],available_cpu_slots=cpus,available_memory_bytes=memory,requested_processes=4,blas_threads_per_process=1,existing_tasks_modified=False,control_only=True)
    print('CPU4_CONTROL_ADMISSION',json.dumps(admission),flush=True)
    task.upload_artifact('cpu4-control-admission',admission,wait_on_upload=True)
    for name,entry in PARALLEL_PAYLOAD.items():
        path=selected/name;body=base64.b64decode(entry['base64']);assert hashlib.sha256(body).hexdigest()==entry['sha256']
        if path.exists():assert path.read_bytes()==body
        else:path.write_bytes(body)
        adapter[name]=entry['sha256']
    route.write_text(json.dumps(dict(kind='V2V_original_qualified_cache_Linux_runtime_adapter_candidate_v1',semantic_ATOL_RTOL=[1e-8,1e-8],adapter_sources=adapter)))
    driver=selected/'parallel_qualified_linux_entry.py'
    out=root/'cpu4-full-unit0-control';log=root/'cpu4-full-unit0-control.log'
    env.update(V2V_FRESH_STATE_PROCESSES='4',MKL_NUM_THREADS='1')
    args=[sys.executable,'-Bu',str(driver),'--route',str(route),'--route-sha256',sha(route),'--database',str(dest),'--database-sha256',pin['sha256'],'--output',str(out)]
    print('CPU4_FULL_UNIT0_STARTED',json.dumps(dict(database_sha256=pin['sha256'],workers=4,expected_counts={k:EXPECTED[k] for k in ('states','events','predictions')})),flush=True)
    with log.open('x') as stream:
        process=subprocess.Popen(args,env=env,cwd=selected,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in process.stdout:
            stream.write(line);stream.flush();print(line,end='',flush=True)
        rc=process.wait()
    task.upload_artifact('cpu4-full-unit0-control-log',log,wait_on_upload=True)
    if rc:
        failure=out/'failure.json'
        if failure.is_file():task.upload_artifact('cpu4-full-unit0-control-failure',failure,wait_on_upload=True)
        raise RuntimeError(('Full control did not pass',rc))
    report=json.loads((out/'result.json').read_bytes()); result=report['result']
    assert set(result)==set(EXPECTED)
    for key,value in EXPECTED.items():
        if key!='max_abs_error':assert result[key]==value,(key,result[key],value)
    assert result['stored_states_and_chosen_outputs_checked'] is True
    execution=report['parallel_execution']
    assert execution['workers']==execution['workers_used']==4
    assert len(execution['process_ids'])==len(set(execution['process_ids']))==4
    assert execution['rank_coverage_complete'] is True and execution['per_process_blas_threads_verified'] is True
    assert execution['blas_inspector_module']=='runtime_readonly'
    assert sorted(s['rank'] for s in execution['shards'])==list(range(4))
    assert len({s['pid'] for s in execution['shards']})==4
    for shard in execution['shards']:
        assert shard['blas_inspector_module']=='runtime_readonly'
        assert shard['BLAS'] and all(pool['interfaces'] and all(i['threads']==1 for i in pool['interfaces']) for pool in shard['BLAS'])
    assert sha(dest)==pin['sha256']
    proof=dict(kind='V2V_CPU4_frozen_oracle_full_unit0_qualification_v1',complete_unit0_parallel_control_passed=True,
               frozen_numeric_oracle_sha256='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865',
               parallel_sources={name:entry['sha256'] for name,entry in PARALLEL_PAYLOAD.items()},
               result=result,historical_reference_result=EXPECTED,parallel_execution=report['parallel_execution'],
               worker=admission['worker'],wall_seconds=report['wall_seconds'],formal_same_resource_speedup_proven=False,
               existing_tasks_modified=False,production_coverage_changed=False)
    task.upload_artifact('cpu4-full-unit0-control-result',out/'result.json',wait_on_upload=True)
    task.upload_artifact('cpu4-full-unit0-qualification',proof,wait_on_upload=True)
    print('CPU4_FULL_UNIT0_QUALIFIED',json.dumps(proof),flush=True)
'''
    new_function = setup + '\n' + continuation
    source = '\n'.join(lines[:node.lineno - 1]) + '\n' + new_function + '\n' + '\n'.join(lines[node.end_lineno:]) + '\n'
    source = source.replace('assert shutil.disk_usage(native).free>454501766510+48*1024**3', 'assert shutil.disk_usage(native).free>8*1024**3')
    source = source.replace("prefix='v2v-independent-raw-factor-'", "prefix='v2v-cpu4-unit0-control-'")
    source = 'PARALLEL_PAYLOAD=' + repr(payload) + '\nEXPECTED=' + repr(expected) + '\n' + source
    compile(source, 'cpu4_full_unit0_control.py', 'exec')
    (ROOT / 'cpu4_full_unit0_control.py').write_text(source)
    manifest = dict(worker_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                    sources={name:entry['sha256'] for name,entry in payload.items()}, expected=expected)
    (ROOT / 'control-build.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    build()
