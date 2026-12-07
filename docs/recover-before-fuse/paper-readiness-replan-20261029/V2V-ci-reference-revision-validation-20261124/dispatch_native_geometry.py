"""Stage and dispatch the native official-test geometric baseline on ClearML."""
import argparse
import fcntl
import io
import json
from pathlib import Path
import tarfile

from audit_native_baseline_inputs import COMPOSITION, REPO, ROOT, original_path
from collect_native_clearml import CoverageReader, OUT
from dispatch_native_learned_ci import PREAMBLE, idle_queue
from dispatch_native_pair_binding import PARENT, asset
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

WORKER = """
import shutil
from tempfile import gettempdir

def run(group):
    root = Path(os.environ['GEOMETRY_ROOT'])
    arguments = [sys.executable,str(root/'run_native_geometry.py'),str(group),str(root)]
    if SEQUENCE_WORKERS:
        arguments[1] = str(root/'run_native_geometry_parallel.py')
        arguments.extend(('--sequence-processes',str(SEQUENCE_WORKERS),
                          '--active-cohorts',str(min(4,len(CASES)))))
    subprocess.run(arguments,cwd=root,check=True)
    output = root/f'output-{group}'
    archive = root/f'geometry-{group}.tar.gz'
    names = ['plan.json','predictions.jsonl','audit.jsonl','timings.json',
             'resources.json','receipt.json','native-geometry-ci-receipt.json']
    if SEQUENCE_WORKERS:
        names.append('native-geometry-sequence-receipt.json')
        receipt=json.loads((output/'receipt.json').read_bytes())
        names.extend(row['path'] for row in receipt['databases'].values())
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for name in names:
            tar.add(output/name,arcname='output/'+name)
    return group,archive


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS and len(set(CASES)) >= 2
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V native official-test geometric baseline',
                     auto_connect_frameworks=False)
    locations = [Path(gettempdir())]
    cache_dir = Path('/clearml_agent_cache')
    if cache_dir.is_dir() and os.access(cache_dir, os.W_OK):
        locations.append(cache_dir)
    scratch_parent = max(locations, key=lambda p: shutil.disk_usage(p).free)
    print('NATIVE_GEOMETRY_BATCH', CASES, SEQUENCE_WORKERS, scratch_parent,
          shutil.disk_usage(scratch_parent).free, flush=True)
    with TemporaryDirectory(prefix='v2v-geometry-', dir=scratch_parent) as scratch:
        root = Path(scratch)
        for record in INPUT.values():
            with tarfile.open(download(record)) as tar:
                tar.extractall(root,filter='data')
        os.environ.update(GEOMETRY_ROOT=str(root),PYTHONPATH=str(root),OPENBLAS_NUM_THREADS='1',
                          OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-m','pip','install','cryptography'],check=True)
        failures = []
        with ProcessPoolExecutor(min(4,len(CASES))) as pool:
            futures = {pool.submit(run,g):g for g in CASES}
            for future in as_completed(futures):
                group = futures[future]
                try:
                    completed,archive = future.result()
                    assert completed == group
                    assert task.upload_artifact(f'geometry-{group}',archive,wait_on_upload=True)
                    print('NATIVE_GEOMETRY_ARCHIVED',group,flush=True)
                except Exception as exc:
                    failures.append(group)
                    print('NATIVE_GEOMETRY_FAILED',group,repr(exc),flush=True)
        if failures:
            raise RuntimeError(f'geometry cohorts failed: {failures}')
    task.close()
"""


def package(sequence_parallel=False, *, prefilter=False):
    audit = ROOT/'native-baseline-input-audit.json'
    reference = ROOT/'project-acceptance-reference.json'
    runner = ROOT/'run_native_geometry.py'
    ci_source = REPO/'transvision/models/event_track_v2x/tracking_v2.py'
    proof = json.loads(audit.read_bytes())
    assert digest(COMPOSITION)==proof['composition_sha256'] and digest(reference)==proof['reference_sha256']
    extras = [(ROOT/name) for name in ('run_native_geometry_parallel.py','assemble_native_sequence_replay.py')] if sequence_parallel else []
    overlays = {str(ci_source.relative_to(REPO)): ci_source}
    if prefilter:
        member = 'transvision/models/event_track_v2x/persistent_forest.py'
        frozen = ROOT.parents[1]/'V2V-state-before-filter-optimization-20261027/full-unit4-retry-preparation/local-overlay-source-check-v1/runtime'
        candidate = frozen/member
        if digest(candidate) != '37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe':
            raise ValueError('geometry state prefilter source differs')
        overlays[member] = candidate
    tag = '-'.join(digest(path)[:12] for path in (audit,runner,*overlays.values(),*extras))
    path = OUT/f'geometry-inputs-{tag}.tar.gz'
    if path.exists():
        return path
    admissions = {}
    for row in json.loads(COMPOSITION.read_bytes())['runs']:
        if row['split']=='official_test':
            admissions[row['seed']]=json.loads(original_path(row['nominal_admission']).read_bytes())
    assert set(admissions)=={1337,2027,3407}
    pending = path.with_suffix('.partial')
    added = set()
    with tarfile.open(pending,'w:gz',compresslevel=2) as tar:
        for file in (audit,reference,runner,*extras):
            tar.add(file,arcname=file.name)
        for member, source in overlays.items():
            tar.add(source,arcname=member)
        for seed,admission in admissions.items():
            for record in admission.values():
                source = original_path(record)
                name = f'nominal-assets/{record["sha256"]}'
                if name not in added:
                    tar.add(source,arcname=name)
                    added.add(name)
                record['path'] = name
            raw = json.dumps(admission,sort_keys=True).encode()
            member = tarfile.TarInfo(f'nominal-admission-{seed}.json')
            member.size = len(raw)
            tar.addfile(member,io.BytesIO(raw))
    pending.replace(path)
    return path


def register_inputs(sequence_parallel=False):
    path = package(sequence_parallel)
    pin = digest(path)
    marker = OUT/f'{path.stem}.upload.json'
    if marker.exists():
        row = json.loads(marker.read_bytes())
        assert row['sha256']==pin
        return row['task']
    from clearml import Task
    from clearml.backend_api.session import Session

    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                     task_name='V2V geometric baseline admissions '+pin[:12],
                     reuse_last_task_id=False,output_uri=Session.get_files_server_host(),
                     auto_connect_frameworks=False)
    assert task.upload_artifact('geometry-inputs',path,wait_on_upload=True)
    task_id = task.id
    marker.write_text(json.dumps(dict(task=task_id,sha256=pin))+'\n')
    task.close()
    return task_id


def worker_program(groups,inputs,sequence_workers=0):
    if type(sequence_workers) is not int or sequence_workers not in (0,*range(2,10)):
        raise ValueError('sequence workers must be disabled or in the range 2 to 9')
    source = PREAMBLE.replace('[1337, 2027, 3407]',repr(groups)).replace('__INPUT__',repr(inputs))
    source = source.replace('__OVERRIDES__','{}')+f'\nSEQUENCE_WORKERS = {sequence_workers}\n'+WORKER
    compile(source,'native_geometry_worker.py','exec')
    return source


def main(replace_failed=None,sequence_workers=0,seed1337_on_5090=False):
    registry = ROOT/'geometry-nine-dispatch.json'
    jobs = json.loads(registry.read_bytes()) if registry.exists() else []
    client = CoverageReader()
    if seed1337_on_5090:
        if replace_failed is not None or sequence_workers < 2:
            raise ValueError('the single-seed run requires sequence-parallel replay')
        groups = [0,1,2]
        existing = [row for row in jobs if row['groups']==groups]
        if existing:
            row, = existing
            return row
    elif replace_failed is None:
        groups = next((batch for batch in ([0,1,2,3],[4,5,6,7,8])
                       if not any(job['groups'] == batch for job in jobs)), None)
        if groups is None:
            return
    else:
        index, = [i for i, job in enumerate(jobs) if job['task'] == replace_failed]
        groups = jobs[index]['groups']
        previous = client._api('tasks.get_by_id', {'task': replace_failed})['task']
        if previous['status'] != 'failed' or previous.get('execution', {}).get('artifacts'):
            raise ValueError('replacement requires a failed task with no artifacts')
        if any(i != index and job['groups'] == groups for i, job in enumerate(jobs)):
            raise ValueError('duplicate geometry batch')
    queue = idle_queue(client)
    if not queue or (seed1337_on_5090 and queue['name']!='GPU4-5090'):
        print('waiting for an idle four-GPU worker')
        return
    owner = json.loads((OUT/'m1-upload.json').read_bytes())['task']
    geometry = client.get_task(register_inputs(bool(sequence_workers)))
    inputs = dict(base=asset(client.get_task(owner),'m1-inputs'),
                  geometry=asset(geometry,'geometry-inputs'))
    code = worker_program(groups,inputs,sequence_workers)
    name = 'V2V native geometry delay groups ' + ' '.join(map(str, groups))
    if replace_failed is not None:
        name += ' replaces ' + replace_failed[:12]
    if sequence_workers:
        name += f' sequence-processes-{sequence_workers}'
    job = register_derived_task(client,client.get_task(PARENT),name,
                                'native_geometry_worker.py',code)
    require_batch(job)
    if job['status']=='created':
        if seed1337_on_5090:
            fresh = idle_queue(client)
            if not fresh or fresh['id']!=queue['id']:
                print('waiting for the idle RTX 5090 quartet',flush=True)
                return
        client._api('tasks.enqueue',{'task':job['id'],'queue':queue['id']})
    row = dict(task=job['id'],groups=groups,queue=queue['name'])
    if seed1337_on_5090:
        row.update(seed=1337,delays_ms=[0,100,200],sequence_processes_per_group=sequence_workers)
    if replace_failed is None:
        jobs.append(row)
    else:
        row['previous_attempt'] = replace_failed
        jobs[index] = row
    pending = registry.with_suffix('.partial')
    pending.write_text(json.dumps(jobs,indent=2)+'\n')
    pending.replace(registry)
    print(row,flush=True)
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--replace-failed')
    parser.add_argument('--sequence-processes',type=int,choices=(0,*range(2,10)),default=0)
    parser.add_argument('--seed1337-on-5090',action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        print(package(bool(args.sequence_processes)))
    else:
        with Path(__file__).open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            main(args.replace_failed,args.sequence_processes,args.seed1337_on_5090)
