"""Build source-bound CPU4 replacements; this script never calls ClearML.

Run only after fetch_qualification.py has saved the completed full-unit0 proof.
The generated workers retain source readback and original semantic checks. They
download the same pinned proof at execution time and use production_entry.py.
"""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL_TASK = 'f7a17ab3dc4847189c1829f815079da3'
CONTROL_SCRIPT_SHA = '3f436fb0d5d634ca71dd2169753ee3b2d47dfd8029d0d77d215899bcfc18f2ff'
GROUPS = (
    dict(label='pair14-41', parent='28732877488d49f1826393189f893987',
         original='original-pair.py', units=[14, 41],
         original_sha256='d34b3af15814b2f9bf294307fa74a95a10b42b7a86c781879677eb4b32affedb'),
    dict(label='5090-50-59-68', parent='663ee16c68c6493c8ba58ba3a5a986ac',
         original='original-worker.py', units=[50, 59, 68],
         original_sha256='6323d40ac625f1de6c2ef80a0b20949106d79bc0232bc8e10c54e28990d27ee2'),
    dict(label='a100-5-23-32-77', parent='14924d7edee047239564758315bda397',
         original='original-a100.py', units=[5, 23, 32, 77],
         original_sha256='0b6e0f66aa518aa78c0049e09840a965c443b4e7a2ae3bb4e259c4af21b8ba28'),
)
PAYLOAD_NAMES = ('parallel_fresh_state.py', 'parallel_qualified_linux_entry.py',
                 'production_entry.py')

# Only execution/staging helpers are introduced. Numerical oracles and unit14's
# connection-local member expansion remain byte-identical in the copied worker.
RUNTIME = r'''
def cpu4_prepare(task, root, selected, adapter, route, env):
    control=Task.get_task(task_id=CPU4_QUALIFICATION_REF['task'])
    assert control.id==CPU4_CONTROL_TASK and str(control.status)=='completed'
    assert sha_code(control.data.script.diff)==CPU4_CONTROL_SCRIPT_SHA
    proof=root/'cpu4-qualification.json'
    download_registered(CPU4_QUALIFICATION_REF,proof)
    for name,entry in CPU4_PAYLOAD.items():
        assert Path(name).name==name
        path=selected/name
        assert not any(p.is_symlink() for p in (path,*path.parents))
        body=base64.b64decode(entry['base64'],validate=True)
        assert hashlib.sha256(body).hexdigest()==entry['sha256']
        if path.exists():assert path.read_bytes()==body
        else:
            with path.open('xb') as stream:stream.write(body)
        adapter[name]=entry['sha256']
    route.write_text(json.dumps(dict(kind='V2V_original_qualified_cache_Linux_runtime_adapter_candidate_v1',semantic_ATOL_RTOL=[1e-8,1e-8],adapter_sources=adapter)))
    env.update(V2V_FRESH_STATE_PROCESSES='4',MKL_NUM_THREADS='1')
    args=['--parallel-qualification',str(proof),'--parallel-qualification-sha256',CPU4_QUALIFICATION_REF['sha256'],'--parallel-qualification-task',CPU4_CONTROL_TASK]
    return selected/'production_entry.py',args

def cpu4_stream(args, env, cwd, log, unit, kind):
    with log.open('xb') as stream:
        process=subprocess.Popen([sys.executable,'-Bu',*args],env=env,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
        try:
            for line in iter(process.stdout.readline,b''):
                stream.write(line);stream.flush()
                print('CPU4_UNIT_PROGRESS '+json.dumps(dict(unit=unit,kind=kind,line=line.decode('utf-8',errors='replace').rstrip('\n'))),flush=True)
            return process.wait()
        except BaseException:
            # Terminate only the child started by this wrapper, never another task.
            if process.poll() is None:process.terminate()
            process.wait()
            raise
        finally:process.stdout.close()

def cpu4_database_space(root, database):
    assert type(database['bytes']) is int and database['bytes']>0
    assert isinstance(database['sha256'],str) and len(database['sha256'])==64
    assert all(c in '0123456789abcdef' for c in database['sha256'])
    assert shutil.disk_usage(root).free>=database['bytes']+48*1024**3

def cpu4_admit(task, root, specs, cpus, available, width):
    assert width==len(specs) and 1<=width<=4
    # The original code accounts for cgroup v2; retain v1 quota limits as well.
    quota=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    period=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if quota.is_file() and period.is_file():
        q,p=int(quota.read_text()),int(period.read_text())
        assert p>0
        if q>0:cpus=min(cpus,q//p)
    assert cpus>=4*width and available>=(4+32*width)*1024**3,(available,cpus,width)
    sources=[];required=48*1024**3
    for spec in specs:
        unit=spec['unit']
        source=spec['producer'] if unit==41 else '67175ab3dbe149a59d77606a8b710e8e'
        previous=Task.get_task(task_id=source)
        assert str(previous.status)=='completed'
        key='unit%d-independent-archive-readback'%unit
        artifact=previous.artifacts[key]
        ref=dict(task=source,key=key,bytes=artifact.size,sha256=artifact.hash)
        path=root/('cpu4-unit%d-source-readback.json'%unit)
        download_registered(ref,path)
        receipt=json.loads(path.read_bytes())
        assert receipt['unit']==unit and receipt['producer']==spec['producer']
        assert receipt['archive']==spec['archive'] and receipt['all_event_ids_and_serialized_outputs_verified'] is True
        database=receipt['database'];cpu4_database_space(root,database)
        required+=database['bytes']+spec['archive']['bytes']
        sources.append(dict(unit=unit,readback=ref,producer=spec['producer'],archive=spec['archive'],database=database))
    free=shutil.disk_usage(root).free
    assert free>=required,(free,required)
    evidence=dict(kind='V2V_CPU4_batch_admission_v1',worker=os.environ['CLEARML_WORKER_ID'],units=[s['unit'] for s in specs],
                  available_cpu_slots=cpus,requested_cpu_processes=4*width,unit_processes=4,
                  available_memory_bytes=available,required_memory_bytes=(4+32*width)*1024**3,
                  free_disk_bytes=free,required_disk_bytes=required,sources=sources,
                  qualification_ref=CPU4_QUALIFICATION_REF,production_numeric_sources_modified=False)
    print('CPU4_BATCH_ADMISSION',json.dumps(evidence),flush=True)
    assert task.upload_artifact('cpu4-batch-admission',evidence,wait_on_upload=True)
'''


def digest(body):
    return hashlib.sha256(body).hexdigest()


def replace_once(source, old, new):
    assert source.count(old) == 1, ('Ambiguous or missing injection point', old[:120])
    return source.replace(old, new, 1)


def assignment(source, name):
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == name)
    return node, ast.literal_eval(node.value)


def render(group, original, payload, qualification_ref, excludes):
    assert digest(original.encode()) == group['original_sha256']
    node, original_specs = assignment(original, 'SPECS')
    specs = [s for s in original_specs if s['unit'] in group['units'] and s['unit'] not in excludes]
    if not specs:
        return None, []
    lines = original.splitlines(keepends=True)
    source = ''.join(lines[:node.lineno-1])+f'SPECS={specs!r}\n'+''.join(lines[node.end_lineno:])
    preflight = "    subprocess.run([sys.executable,'-Bu',str(driver),'--route',str(route),'--route-sha256',sha(route),'--preflight-only'],env=env,check=True)"
    source = replace_once(source, preflight,
        "    driver,cpu4_qualification_args=cpu4_prepare(task,root,selected,adapter,route,env)\n"
        "    subprocess.run([sys.executable,'-Bu',str(driver),'--route',str(route),'--route-sha256',sha(route),'--preflight-only','--unit',str(SPECS[0]['unit']),*cpu4_qualification_args],env=env,check=True)")
    args = "args=[str(driver),'--route',str(route),'--route-sha256',sha(route),'--database',str(db),'--database-sha256',p['sha256'],'--output',str(out)]"
    source = replace_once(source, args, args+"+['--unit',str(n),*cpu4_qualification_args]")
    call = "with log.open('xb') as f:rc=subprocess.run([sys.executable,'-Bu',*args],env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT).returncode"
    source = replace_once(source, call, "rc=cpu4_stream(args,env,d,log,n,k)")
    source = replace_once(source, "p=r['database'];db=d/'sequence.sqlite'",
                          "p=r['database'];db=d/'sequence.sqlite';cpu4_database_space(root,p)")
    source = replace_once(source,
        "    assert cpus >= width and available >= (4 + 8*width)*gib, (available, cpus, width)",
        "    cpu4_admit(task,root,SPECS,cpus,available,width)")
    source = replace_once(source, "prefix='v2v-independent-raw-factor-'", "prefix='v2v-cpu4-qualified-batch-'")
    injected = ('CPU4_CONTROL_TASK='+repr(CONTROL_TASK)+'\nCPU4_CONTROL_SCRIPT_SHA='+repr(CONTROL_SCRIPT_SHA)
                +'\nCPU4_QUALIFICATION_REF='+repr(qualification_ref)+'\nCPU4_PAYLOAD='+repr(payload)+'\n'+RUNTIME+'\n')
    source = replace_once(source, 'def run_semantics(task,root):', injected+'def run_semantics(task,root):')
    # Assert source identities and retained special-case semantics before
    # emitting the copied worker; none of these definitions is replaced.
    for name in ('PLAN','CONTROL','ASSET') + (('CAUSAL_ADAPTER','CAUSAL_ADAPTER_SHA','ORACLES') if group['label']=='pair14-41' else ()):
        assert assignment(source,name)[1] == assignment(original,name)[1], name
    if group['label']=='pair14-41':
        for literal in ("Task.get_task(task_id=spec['producer']) if n==41 else prior",
                        "(('fresh_state','causal','conditional_action_search') if n==14 else ('fresh_state',))",
                        "if k=='causal' and needs_expand:","args=[str(adapter),'--database'"):
            assert literal in source
    assert "assert shutil.disk_usage(native).free>454501766510+48*1024**3" in source
    compile(source, 'cpu4-'+group['label']+'.py', 'exec')
    return source, [s['unit'] for s in specs]


def build(excludes=()):
    qualification = (ROOT/'cpu4-qualification.json').read_bytes()
    ref = json.loads((ROOT/'cpu4-qualification-ref.json').read_bytes())
    assert set(ref) == {'task','key','bytes','sha256'}
    assert ref['task'] == CONTROL_TASK and ref['key'] == 'cpu4-full-unit0-qualification'
    assert ref['bytes'] == len(qualification) and ref['sha256'] == digest(qualification)
    proof = json.loads(qualification)
    assert proof['kind'] == 'V2V_CPU4_frozen_oracle_full_unit0_qualification_v1'
    assert proof['complete_unit0_parallel_control_passed'] is True
    payload = {}
    for name in PAYLOAD_NAMES:
        body=(ROOT/name).read_bytes();compile(body,name,'exec')
        payload[name]=dict(sha256=digest(body),base64=base64.b64encode(body).decode())
    assert proof['parallel_sources'] == {name:payload[name]['sha256'] for name in PAYLOAD_NAMES[:2]}
    exclusions = {53,*excludes}
    late = ROOT/'late-completed-units.json'
    if late.exists():
        newly_complete = json.loads(late.read_bytes())
        assert isinstance(newly_complete,list) and all(type(i) is int for i in newly_complete)
        exclusions.update(newly_complete)
    assert all(type(i) is int and 0<=i<81 for i in exclusions)
    output=[]
    for group in GROUPS:
        original=(ROOT/group['original']).read_text()
        source,units=render(group,original,payload,ref,exclusions)
        if source is None:continue
        filename='cpu4-'+group['label']+'.py'
        (ROOT/filename).write_text(source)
        control=assignment(original,'CONTROL')[1]
        adapter={name:next(pin for path,pin in control['files'].items()
                           if path.endswith('/V2V-unit6-Linux-independent-route-candidate-20261101/'+name))
                 for name in ('qualified_query_cache_linux_entry.py','runtime_readonly.py')}
        adapter.update({name:entry['sha256'] for name,entry in payload.items()})
        route=dict(kind='V2V_original_qualified_cache_Linux_runtime_adapter_candidate_v1',
                   semantic_ATOL_RTOL=[1e-8,1e-8],adapter_sources=adapter)
        output.append(dict(label=group['label'],parent=group['parent'],units=units,
                           script=str(ROOT/filename),source_sha256=digest(source.encode()),
                           qualification_ref=ref,original_source_sha256=group['original_sha256'],
                           fresh_route=route,fresh_route_sha256=digest(json.dumps(route).encode()),
                           payload_sources={name:entry['sha256'] for name,entry in payload.items()},
                           cpu_processes=4*len(units),minimum_memory_GiB=4+32*len(units),
                           original_disk_gate_preserved=True))
    manifest=dict(kind='V2V_CPU4_qualified_batch_build_v1',batches=output,
                  excluded_units=sorted(exclusions),qualification_ref=ref,
                  build_source_sha256=digest(Path(__file__).read_bytes()),
                  clearml_write_performed=False,old_tasks_modified=False)
    (ROOT/'cpu4-batches.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-units',default='',help='Comma-separated units with newly verified terminal receipts')
    args=parser.parse_args()
    build([int(value) for value in args.exclude_units.split(',') if value.strip()])
