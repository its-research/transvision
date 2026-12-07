"""One authorized Linux final report collection; original validators unchanged.

No model/event oracle, task mutation, deletion, GPU math, or automatic retry.
The package preserves original absolute evidence paths inside this container.
"""
from pathlib import Path, PurePosixPath
import datetime
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile

SOURCE = '18abed2123c14d63ac411ec7ea6ba611'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
FILES = 'http://10.100.34.118:8081'
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PREFIX = Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
COLLECTOR = PREFIX/'teacher3407-3090-optimized-restart-20261029'
PACKAGE_BYTES = 58518202
PACKAGE_SHA = 'd2c68d9d21132f292eab2dada279b8cf87a08bc9e562e9d09ee2b20a5d1bb4e9'
MANIFEST_SHA = '54aaa2cce57953c93947c96791fb5f3ba7127b884d073d93f2cbf112449c6c2e'
PINS = {
    'collector': '8776382c61364d71d55ce2691f43ef7ae07bc3120c0882edc54d8f22a7fc124a',
    'bridge': '272b0b616c0f1772b70d66fc856585a7af3d92efe272be966461e5cd07773b11',
    'release': '8f97111814bfb4f1306e7506af8f8407fe61bbac8592182e339778de1d47c482',
    'submission': '641c4d0b45bac7119638d5efb705c2c6267a74d3451f1bc469065f078c242f63',
    'five_index': 'eb255089f06c0ca752b37ed20eb3f6f888b9ec8dab43a102e2915d4ef2f0612b',
    'target_script': '711b05277b6b5f48e8a1358176a71678f89740a79ceecb34160cd1f7b9020262',
}
GROUPS = {
    '10.100.34.18-A100:gpu0,1,2,3': {
        '1127a71f-f719-b690-0ba8-964a5aae51a1', '34b2e1f1-f1e9-9b47-b959-25a229ad3f8c',
        '61cda1ee-cb79-9c9c-16fe-8e77bc60c51f', '805b5ff4-452d-24ef-5ceb-cf0531a9e6dc'},
    '10.100.34.18-A100:gpu4,5,6,7': {
        '4c2f5864-985f-a768-63f4-8e018a8722fb', 'decfb0b5-3433-6a46-d51f-e3e295928133',
        'fb345e2e-e231-9037-fbd3-ba0218db9997', 'fca4bf43-c561-4454-5a83-74680cf58784'},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def validate_plan(plan):
    require(plan['approved'] is True and plan['scope'] == 'teacher3407_A100_original_terminal_collection_and_sixscope_once', 'specific authorization')
    require(type(plan['maximum_attempts']) is int and plan['maximum_attempts'] == 1, 'single attempt')
    require(plan['automatic_retry'] is False and plan['source_deletion_allowed'] is False, 'preserve inputs')
    require(plan['source_task'] == SOURCE, 'same teacher Task')
    require(plan['package_bytes'] == PACKAGE_BYTES and plan['package_sha256'] == PACKAGE_SHA, 'frozen package')
    require(plan['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and plan['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'original tolerances')
    require(plan['sequences'] == 46 and plan['events'] == 7445 and plan['factor_rows'] == 223355, 'teacher cohort')
    require(plan['targets'] == 5560061, 'teacher labels')


def safe_name(name):
    require(type(name) is str and name not in ('', '.', '..'), 'explicit file name')
    relative = PurePosixPath(name)
    require(name and not relative.is_absolute() and '..' not in relative.parts and relative.as_posix() == name, 'regular relative path')
    require('\\' not in name, 'no alternate separators')
    return relative


def inspect_package(package):
    require(sha(package) == PACKAGE_SHA and package.stat().st_size == PACKAGE_BYTES, 'registered package readback')
    with tarfile.open(package, 'r:gz') as archive:
        items = archive.getmembers()
        require(len(items) == 732 and len({m.name for m in items}) == 732, 'complete unique package')
        require(all(m.isfile() for m in items), 'no special members')
        for member in items:
            safe_name(member.name)
        raw = archive.extractfile('source-package-manifest.json').read()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'source manifest')
    manifest = json.loads(raw)
    require(manifest['base_path'] == str(BASE) and manifest['target_task'] == SOURCE, 'original namespace')
    records = manifest['files']
    require(len(records) == 731 and sum(r['bytes'] for r in records.values()) == 138485344, 'complete input bytes')
    require(manifest['original_code_or_gate_changed'] is False, 'unchanged original programs')
    require({m.name for m in items} == set(records)|{'source-package-manifest.json'}, 'exact members')
    return records


def extract_package(package):
    require(not BASE.exists(), 'preserve pre-existing namespace')
    require(not any(p.is_symlink() for p in (BASE, *BASE.parents)), 'ordinary namespace')
    records = inspect_package(package)
    BASE.mkdir(parents=True)
    with tarfile.open(package, 'r|gz') as archive:
        for member in archive:
            if member.name == 'source-package-manifest.json':
                continue
            relative = safe_name(member.name)
            spec = records[member.name]
            require(type(spec['bytes']) is int and 0 <= spec['bytes'] <= 64*1024**2, 'bounded original member')
            require(member.size == spec['bytes'], 'member length')
            path = BASE/relative
            require(not any(p.is_symlink() for p in (path, *path.parents)), 'no symlinks')
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with archive.extractfile(member) as source, path.open('xb') as target:
                for block in iter(lambda: source.read(4*1024**2), b''):
                    target.write(block)
                    h.update(block)
            require(path.stat().st_size == spec['bytes'] and h.hexdigest() == spec['sha256'], 'full member SHA')
    verify_sources(records)
    return records


def verify_sources(records):
    for name, spec in records.items():
        p = BASE/safe_name(name)
        require(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 'ordinary original file')
        require(p.stat().st_size == spec['bytes'] and sha(p) == spec['sha256'], 'original source unchanged')


def artifact_identities(task):
    return {name:(a.size, a.hash, a.url) for name,a in task.artifacts.items()}


def validate_worker_ownership(rows, task_id, actual, processes):
    require(set(rows) == set(GROUPS)|{'10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'}, 'three physical workers')
    selected = [name for name in GROUPS if (rows[name].get('task') or {}).get('id') == task_id]
    require(len(selected) == 1, 'four-card owner')
    require(not rows['10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'].get('task'), 'no eight-card overlap')
    require(actual == GROUPS[selected[0]], 'actual physical UUID set')
    require(not processes, 'preserve existing GPU compute')
    return selected[0]


def admit(task, source, workspace):
    import uuid
    from clearml.backend_api.session import Session
    response = Session().send_request('workers', 'get_all', json={'last_seen':90})
    response.raise_for_status()
    body = response.json()
    require(body['meta']['result_code'] == 200, 'fresh worker read')
    workers = body['data']['workers']
    rows = {w['id']:w for w in workers if w['id'].startswith('10.100.34.18-A100:gpu')}
    devices = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader,nounits'], text=True).splitlines()
    actual = {str(uuid.UUID(v.strip().removeprefix('GPU-'))) for v in devices}
    processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'], text=True).strip()
    selected = validate_worker_ownership(rows,task.id,actual,processes)
    memory = {line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    require(memory['MemAvailable'] > 8*1024**3, 'original RAM reserve')
    sizes = [a.size for a in source.artifacts.values()]
    require(all(type(n) is int and n >= 0 for n in sizes), 'all registered sizes')
    required = 2*sum(sizes) + 2*138485344 + PACKAGE_BYTES + 8*1024**3 + 2*1024**2
    require(shutil.disk_usage('/').free > required and shutil.disk_usage(workspace).free > required, 'complete collection, transport, and original disk reserve')
    return dict(selected_worker=selected,physical_UUIDs=sorted(actual),observed_A100_workers={k:(v.get('task') or {}).get('id') for k,v in rows.items()},
                MemAvailable=memory['MemAvailable'],CPU_affinity=sorted(os.sched_getaffinity(0)),required_free_bytes=required,
                root_free_bytes=shutil.disk_usage('/').free,cache_free_bytes=shutil.disk_usage(workspace).free,
                added_resource_caps=False,GPU_disabled=False,GPU_math_executed=False,
                installed_versions={name:importlib.metadata.version(name) for name in ('clearml','numpy','torch')})


def fetch_package(artifact, destination):
    import requests
    from clearml.backend_api.session import Session
    require(artifact.size == PACKAGE_BYTES and artifact.hash == PACKAGE_SHA, 'published identity')
    require(artifact.url.startswith(FILES+'/'), 'original file server')
    h = hashlib.sha256()
    count = 0
    with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                      stream=True, allow_redirects=False, timeout=(20,120)) as response:
        require(response.status_code == 200, 'no redirect or HTTP retry')
        response.raw.decode_content = False
        with destination.open('xb') as stream:
            for block in iter(lambda: response.raw.read(4*1024**2), b''):
                count += len(block)
                require(count <= PACKAGE_BYTES, 'bounded package')
                h.update(block)
                stream.write(block)
    require(count == PACKAGE_BYTES and h.hexdigest() == PACKAGE_SHA, 'full published bytes')


def run_original(command, workspace, name):
    with (workspace/(name+'.stdout')).open('xb') as stdout, (workspace/(name+'.stderr')).open('xb') as stderr:
        result = subprocess.run(command, env=os.environ.copy(), stdout=stdout, stderr=stderr)
    require(result.returncode == 0, 'original '+name+' failed; preserve without retry')


def preserve_outputs(output, workspace):
    paths = list(output.rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'no result symlinks')
    files = {str(p.relative_to(output)):p for p in paths if p.is_file()}
    for name in ('collector.stdout','collector.stderr','sixscope.stdout','sixscope.stderr'):
        if (workspace/name).is_file():
            files['runtime/'+name] = workspace/name
    records = {}
    for name, path in sorted(files.items()):
        safe_name(name)
        require(not any(p.is_symlink() for p in (path, *path.parents)), 'regular result')
        records[name] = dict(bytes=path.stat().st_size,sha256=sha(path))
    archive = workspace/'complete-final-collection-evidence.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=1) as stream:
        for name, path in sorted(files.items()):
            stream.add(path, arcname=name, recursive=False)
    seen = set()
    with tarfile.open(archive, 'r|gz') as stream:
        for member in stream:
            require(member.isfile() and member.name in records and member.name not in seen, 'complete preserved output')
            h = hashlib.sha256()
            count = 0
            with stream.extractfile(member) as content:
                for block in iter(lambda: content.read(4*1024**2), b''):
                    h.update(block)
                    count += len(block)
            require(dict(bytes=count,sha256=h.hexdigest()) == records[member.name], 'preserved member SHA')
            seen.add(member.name)
    require(seen == set(records), 'all output members')
    for name, path in files.items():
        require(dict(bytes=path.stat().st_size,sha256=sha(path)) == records[name], 'unchanged saved outputs')
    index = workspace/'complete-final-collection-evidence-index.json'
    write(index, dict(archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),members=records,
                      all_member_SHA_readback_passed=True,original_directories_retained=True))
    return archive,index


def main():
    require(platform.system() == 'Linux' and not sys.flags.optimize, 'original assertions require Linux without optimization')
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='teacher3407 original terminal collection and sixscope once',reuse_last_task_id=False,
                     auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=FILES)
    plan = json.loads(task.get_parameters()['General/collection'])
    validate_plan(plan)
    require(sha(__file__) == plan['entry_sha256'], 'registered entry source')
    source = Task.get_task(task_id=SOURCE)
    source.reload()
    require(str(source.status) == 'completed', 'completed target required; dispatcher must hold before submission')
    require(hashlib.sha256(source.data.script.diff.encode()).hexdigest() == PINS['target_script'], 'same target source')
    require(task.data.to_dict()['container']['image'] == source.data.to_dict()['container']['image'] and IMAGE in task.data.to_dict()['container']['image'], 'same frozen image')
    before = artifact_identities(source)
    workspace = Path('/clearml_agent_cache')/('rbf-teacher3407-final-'+task.id)
    require(workspace.parent.is_dir() and not workspace.exists(), 'fresh owned workspace')
    require(not any(p.is_symlink() for p in (workspace, *workspace.parents)), 'ordinary owned workspace')
    workspace.mkdir()
    result = dict(source_task=SOURCE,collection_task=task.id,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  automatic_retry=False,teacher_task_modified=False,numerical_oracles_reexecuted=False,
                  complete46_six_scope_numeric_coverage=False,full_teacher_scientific_acceptance=False,
                  priority_training_admitted=False,full_A_K_complete=False)
    output = BASE/('final-collection-'+task.id)
    try:
        result['resources'] = admit(task,source,workspace)
        write(workspace/'resources.json',result['resources'])
        owner = Task.get_task(task_id=plan['publication_task'])
        owner.reload()
        require(str(owner.status) == 'completed', 'completed package publication')
        package = workspace/'frozen-sources.tar.gz'
        fetch_package(owner.artifacts['original-terminal-and-sixscope-sources'],package)
        records = extract_package(package)
        output.mkdir()
        here = BASE/COLLECTOR
        collector,bridge = here/'collect_optimized_remaining45.py',here/'join_optimized_targets_source_aware_five_scopes_v2.py'
        release,submission = here/'dispatch/release.json',here/'dispatch/replace-state.json'
        five = BASE/PREFIX/'full46-source-aware-five-scope-completion-20261030/summary-schema-v2/full46-source-aware-five-scope-report-index.json'
        for role,path in (('collector',collector),('bridge',bridge),('release',release),('submission',submission),('five_index',five)):
            require(sha(path) == PINS[role], 'original '+role)
        os.environ['PYTHONDONTWRITEBYTECODE']='1'
        targets = output/'targets'
        run_original([sys.executable,'-B',str(collector),'--release',str(release),'--release-sha256',PINS['release'],
                      '--submission',str(submission),'--submission-sha256',PINS['submission'],'--output',str(targets)],workspace,'collector')
        target_index,binding = targets/'source-aware46-index.json',targets/'execution-binding.json'
        target_join = targets/'full46-source-bound-join/complete46-source-bound-numeric-join.json'
        six = output/'sixscope'
        run_original([sys.executable,'-B',str(bridge),'--five-index',str(five),'--five-index-sha256',PINS['five_index'],
                      '--target-index',str(target_index),'--target-index-sha256',sha(target_index),
                      '--execution-binding',str(binding),'--execution-binding-sha256',sha(binding),
                      '--completed-target-join',str(target_join),'--completed-target-join-sha256',sha(target_join),
                      '--output',str(six)],workspace,'sixscope')
        joined = six/'source-aware-six-scope-optimized-target-full46-join-v2.json'
        proof = read(joined)
        require(proof['complete46_six_scope_numeric_coverage'] is True and proof['sequence_count'] == 46, 'complete original sixscope join')
        require(proof['totals'] == dict(events=7445,labels=5560061,factors=223355), 'original teacher totals')
        require(proof['semantic_ATOL_RTOL'] == [1e-8,1e-8] and proof['factor_ATOL_RTOL'] == [1e-4,1e-4], 'original thresholds')
        require(proof['full_teacher_scientific_acceptance'] is False and proof['priority_training_admitted'] is False, 'preserve original claim boundaries')
        verify_sources(records)
        source.reload()
        require(str(source.status) == 'completed' and artifact_identities(source) == before, 'unchanged original Task')
        require(hashlib.sha256(source.data.script.diff.encode()).hexdigest() == PINS['target_script'], 'target source unchanged')
        result.update(complete46_six_scope_numeric_coverage=True,sixscope_report_sha256=sha(joined),
                      original_sources_unchanged=True,finished=datetime.datetime.now(datetime.timezone.utc).isoformat())
    except BaseException as error:
        result['error_type']=type(error).__name__
        raise
    finally:
        result_path = workspace/'result.json'
        outputs=[result_path,workspace/'resources.json']
        preservation_error=None
        if output.is_dir():
            try:
                outputs.extend(preserve_outputs(output,workspace))
            except BaseException as error:
                preservation_error=type(error).__name__
                result['preservation_error_type']=preservation_error
            outputs.extend([output/'targets/terminal-remaining45-collection.json',
                            output/'sixscope/source-aware-six-scope-optimized-target-full46-join-v2.json'])
        outputs.extend(workspace/name for name in ('collector.stdout','collector.stderr','sixscope.stdout','sixscope.stderr'))
        write(result_path,result)
        errors=[]
        for path in outputs:
            if path.is_file():
                try:
                    require(task.upload_artifact(path.name,artifact_object=str(path),delete_after_upload=False,
                                                 wait_on_upload=True,retries=0), 'upload returned false')
                except BaseException as error:
                    errors.append(dict(name=path.name,error_type=type(error).__name__))
        require(not errors, 'registered output upload incomplete; preserve without retry')
        require(preservation_error is None, 'preservation incomplete; retain original directories without retry')


if __name__ == '__main__':
    main()
