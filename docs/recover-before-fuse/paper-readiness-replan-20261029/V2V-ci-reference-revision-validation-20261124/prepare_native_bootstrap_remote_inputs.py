"""Bind canonical bootstrap inputs to existing, independently read ClearML archives."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from collect_native_clearml import CoverageReader, OUT, metadata_for
from collect_native_m1 import download_verified
from dispatch_native_m1_readback import worker_inputs
from dispatch_native_pair_binding import asset
from dispatch_pair_trackeval import main_readback_paths
from prepare_native_bootstrap_cohort_plan import ALIASES, INPUT, ROOT, SEQMAP, binding, extend_work_plan, plan
from read_native_metric_receipt import digest
from tools.event_track_v2x.evaluate_v2v4real_native_vehicle import SOURCE_HASHES, source_evidence

PRED = 'AB3DMOT/results/v2v4real/rbf_vehicle/data_0'
GT = 'AB3DMOT/scripts/KITTI/v2v4real_val_label'
M4 = ROOT/'native-bootstrap-m4-official-input-addendum.json'
M0 = ROOT/'native-bootstrap-m0-official-input-addendum.json'
PLAN = ROOT/'native-bootstrap-cohort-work-plan-with-m4.json'
OUTPUT = ROOT/'native-bootstrap-canonical-remote-inputs.json'
PLAN_WITH_M0 = ROOT/'native-bootstrap-cohort-work-plan-with-m4-and-m0.json'
OUTPUT_WITH_M0 = ROOT/'native-bootstrap-canonical-remote-inputs-with-m0.json'
FROZEN = ROOT.parents[1]/'K-v2v-native-cluster-bootstrap-20261012'
PINNED_PYTHON = 'interpreter/cpython-3.10.19-linux-x86_64-gnu/bin/python3.10'


def materialize(job, archive_path, output, author_sequence_map=None):
    """Open precisely the bound archive members into one fresh native input tree."""
    source = Path(archive_path)
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError('a fresh native input directory is required')
    if source.stat().st_size != job['archive']['bytes'] or digest(source) != job['archive']['sha256']:
        raise ValueError('native archive bytes differ from the verified registration')
    paths = dict(job['member_paths'])
    expected = dict(job['native_input_hashes'])
    required = {SEQMAP} | {f'{role}/{i:04d}.txt' for role in (PRED,GT) for i in range(9)}
    if set(expected) != required or set(paths) != required-{SEQMAP}:
        raise ValueError('native archive member plan is incomplete')
    specification = job['sequence_map']
    if specification['sha256'] != expected[SEQMAP]:
        raise ValueError('native sequence map binding differs')
    if specification['kind'] == 'native_archive_member':
        paths[SEQMAP] = specification['member']
        paths['report.json'] = 'formal/report.json'
        expected['report.json'] = job['formal_report_sha256']
    elif specification['kind'] != 'pinned_author_source' or author_sequence_map is None:
        raise ValueError('pinned author sequence map required')
    pending = {member:name for name,member in paths.items()}
    if len(pending) != len(paths):
        raise ValueError('duplicate native archive member binding')
    with TemporaryDirectory(prefix='native-input-stage-',dir=output.parent) as staging:
        tree = Path(staging)/'work'
        tree.mkdir()
        with tarfile.open(source,'r|*') as stream:
            for member in stream:
                if member.name not in pending:
                    continue
                name = pending.pop(member.name)
                if not member.isfile():
                    raise ValueError('native input member must be a regular file')
                dest = tree/name
                dest.parent.mkdir(parents=True,exist_ok=True)
                with stream.extractfile(member) as src, dest.open('xb') as dst:
                    shutil.copyfileobj(src,dst)
                if not pending:
                    break
        if pending:
            raise ValueError('bound native inputs are missing from the archive')
        if specification['kind'] == 'pinned_author_source':
            shutil.copyfile(author_sequence_map,tree/SEQMAP)
        if any(digest(tree/name) != pin for name,pin in expected.items()):
            raise ValueError('staged native input or report bytes differ')
        if 'report.json' in expected:
            (tree/'report.json').unlink()
        tree.rename(output)


def registered_archive(client, spec, destination, local_copy=None):
    task = client._api('tasks.get_by_id', {'task':spec['task']})['task']
    if task['status'] != 'completed' or asset(task, spec['key']) != spec:
        raise ValueError('registered native artifact does not match its completed producer')
    if local_copy is None:
        download_verified(client, metadata_for(task, spec['key']), destination)
        return destination
    local = Path(local_copy)
    if local.stat().st_size != spec['bytes'] or digest(local) != spec['sha256']:
        raise ValueError('local archive differs from registered bytes')
    return local


def canonical_job(manifest_path, manifest_sha256, method, group):
    manifest = checked_json(manifest_path,manifest_sha256,'formal bootstrap manifest')
    return manifest, select_canonical_job(manifest,method,group)


def checked_json(path, sha256, label):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f'{label} digest differs')
    return json.loads(raw)


def select_canonical_job(manifest, method, group):
    jobs = [row for row in manifest['jobs'] if (row['canonical_method'],row['canonical_group']) == (method,group)]
    if len(jobs) != 1 or (jobs[0]['method'],jobs[0]['group']) != (method,group):
        raise ValueError('select one canonical method and cohort from the manifest')
    return jobs[0]


def staging_record(manifest_sha256, manifest, job, source):
    return dict(method=job['method'],group=job['group'],manifest_sha256=manifest_sha256,
                runtime_sha256=manifest['native_runtime']['sha256'],archive_sha256=job['archive']['sha256'],
                native_input_set_sha256=job['native_input_set_sha256'],
                shared_draw_plan_sha256=job['shared_draw_plan_sha256'],
                verified_native_files=len(job['native_input_hashes']),author_source=source_evidence(source))


def stage_canonical_job(client, manifest_path, manifest_sha256, method, group, output, *,
                        runtime_archive=None, input_archive=None):
    """Materialize one canonical cohort, the author source and the frozen draws."""
    manifest, job = canonical_job(manifest_path,manifest_sha256,method,group)
    frozen = FROZEN/'frozen-draws-plan.json'
    if digest(frozen) != manifest['frozen_draws_plan_sha256'] or digest(frozen) != job['shared_draw_plan_sha256']:
        raise ValueError('the frozen draw manifest differs')
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix='native-canonical-stage-',dir=output.parent) as scratch:
        work = Path(scratch)
        tree = work/'ready'
        tree.mkdir()
        runtime = manifest['native_runtime']
        package = registered_archive(client,runtime,work/'runtime.tar.gz',runtime_archive)
        with tarfile.open(package,'r:gz') as bundle:
            for name in SOURCE_HASHES:
                member = bundle.getmember('source/'+name)
                if not member.isfile():
                    raise ValueError('author sources must be regular archive members')
                target = tree/'source'/name
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.extractfile(member) as src, target.open('xb') as dest:
                    shutil.copyfileobj(src,dest)
        receipt = staging_record(manifest_sha256,manifest,job,tree/'source')
        inputs = registered_archive(client,job['archive'],work/'inputs.tar.gz',input_archive)
        materialize(job,inputs,tree/'staged',tree/'source'/SEQMAP)
        for name,pin in json.loads(frozen.read_bytes())['files'].items():
            if Path(name).name != name or digest(FROZEN/name) != pin:
                raise ValueError('the frozen draw bytes differ')
            shutil.copyfile(FROZEN/name,tree/name)
        shutil.copyfile(frozen,tree/frozen.name)
        (tree/'job.json').write_text(json.dumps(job,indent=2)+'\n')
        (tree/'staging-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        tree.rename(output)
    return receipt


def run_registered_range(client, manifest_path, manifest_sha256, method, group, output, start, stop,
                         admission_record, *, runtime_archive=None, input_archive=None,
                         max_match_states=None, reuse_staged=False, runtime_dir=None):
    """Stage and execute a single admitted ClearML archive range."""
    if reuse_staged and (runtime_archive is not None or input_archive is not None):
        raise ValueError('reuse staged inputs without supplying archive paths')
    if str(FROZEN) not in sys.path:
        sys.path.insert(0,str(FROZEN))
    from run_native_cluster_bootstrap import require_resource_admission
    from run_native_reuse_draw_block import execute_formal_block

    require_resource_admission(admission_record, manifest_sha256)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('formal bootstrap requires CUDA to be disabled before process start')
    plan_path = FROZEN/'frozen-draws-plan.json'
    total = json.loads(plan_path.read_bytes())['draws']
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= total:
        raise ValueError('invalid native draw range')
    output = Path(output).absolute()
    if reuse_staged:
        manifest, job = canonical_job(manifest_path,manifest_sha256,method,group)
        stage = staging_record(manifest_sha256,manifest,job,output/'source')
        if (json.loads((output/'job.json').read_bytes()) != job
                or json.loads((output/'staging-receipt.json').read_bytes()) != stage):
            raise ValueError('staged cohort provenance differs from the bound manifest')
    else:
        stage = stage_canonical_job(client,manifest_path,manifest_sha256,method,group,output,
                                    runtime_archive=runtime_archive,input_archive=input_archive)
        job = json.loads((output/'job.json').read_bytes())
    result = output/f'draws-{start}-{stop}.npz'
    manifest = dict(path=manifest_path,sha256=manifest_sha256)
    if runtime_dir is None:
        receipt = execute_formal_block(job, output/'source', output/'staged', output/plan_path.name,
                                       stage['runtime_sha256'], start, stop, result, manifest, admission_record,
                                       reuse_caches=True,max_match_states=max_match_states)
    else:
        receipt = run_pinned_block(runtime_dir,output,stage['runtime_sha256'],start,stop,result,
                                   manifest,admission_record,max_match_states)
    receipt['staging_receipt_sha256'] = digest(output/'staging-receipt.json')
    with TemporaryDirectory(prefix='.native-receipt-',dir=output) as scratch:
        temporary = Path(scratch)/result.with_suffix('.json').name
        temporary.write_text(json.dumps(receipt,indent=2)+'\n')
        os.link(temporary,result.with_suffix('.json'))
    return receipt


def run_pinned_block(runtime, cohort, runtime_sha256, first, stop, result, manifest, admission, cache_limit):
    command = [str(runtime/PINNED_PYTHON),str(FROZEN/'run_native_reuse_draw_block.py'),
               '--job',str(cohort/'job.json'),'--source',str(cohort/'source'),
               '--staged',str(cohort/'staged'),'--plan',str(cohort/'frozen-draws-plan.json'),
               '--runtime-sha256',runtime_sha256,'--start',str(first),'--stop',str(stop),
               '--output',str(result),'--reuse-caches',
               '--formal-manifest',str(manifest['path']),manifest['sha256'],
               '--resource-admission',str(admission['path']),admission['sha256']]
    if cache_limit is not None:
        command.extend(('--max-match-states',str(cache_limit)))
    env = dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(runtime/'modules',ROOT.parents[3]))),
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    last = ''
    with subprocess.Popen(command,env=env,stdout=subprocess.PIPE,text=True) as process:
        for line in process.stdout:
            last = line
            print(line,end='',flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode,command)
    return json.loads(last)


def run_cohort_ranges(manifest, manifest_sha256, cohort, output, admission, runtime_archive, input_archive,
                      max_match_states, runtime_dir):
    client = CoverageReader()
    results = []
    for index,(start,stop) in enumerate(cohort['ranges']):
        paths = {} if index else dict(runtime_archive=runtime_archive,input_archive=input_archive)
        results.append(run_registered_range(client,manifest,manifest_sha256,cohort['method'],cohort['group'],
                                             output,start,stop,admission,max_match_states=max_match_states,
                                             reuse_staged=bool(index),runtime_dir=runtime_dir,**paths))
    return results


def select_batch(manifest_path, manifest_sha256, cohorts, cpu_quota):
    keys = {(row['method'],row['group']) for row in cohorts}
    if not 2 <= len(cohorts) <= 4 or len(keys) != len(cohorts):
        raise ValueError('a batch requires two to four distinct canonical cohorts')
    if len(cohorts) > cpu_quota:
        raise ValueError('cohort process count exceeds the admitted CPU quota')
    manifest = checked_json(manifest_path,manifest_sha256,'formal bootstrap manifest')
    total = json.loads((FROZEN/'frozen-draws-plan.json').read_bytes())['draws']
    selected = []
    for cohort in cohorts:
        method,group = cohort['method'],cohort['group']
        job = select_canonical_job(manifest,method,group)
        ranges = cohort['ranges']
        if (not ranges or any(len(r) != 2 or any(type(n) is not int for n in r)
                              or not 0 <= r[0] < r[1] <= total for r in ranges)):
            raise ValueError(f'invalid draw ranges for {method}/{group}')
        ordered = sorted(ranges)
        if any(a[1] > b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError(f'overlapping draw ranges for {method}/{group}')
        selected.append((cohort,job['archive']))
    return manifest,selected


def run_registered_batch(client, manifest_path, manifest_sha256, cohorts, output, admission_record, *,
                         runtime_archive=None, max_match_states=None, on_block_complete=None,
                         fixed_runtime=False):
    """Process two to four admitted cohorts concurrently and stage each only once."""
    if str(FROZEN) not in sys.path:
        sys.path.insert(0,str(FROZEN))
    from run_native_cluster_bootstrap import require_resource_admission

    admission = require_resource_admission(admission_record,manifest_sha256)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('formal bootstrap requires CUDA to be disabled before process start')
    manifest,parallel_units = select_batch(manifest_path,manifest_sha256,cohorts,admission['CPU_quota'])
    output = Path(output).absolute()
    output.mkdir()
    with TemporaryDirectory(prefix='native-batch-inputs-',dir=output.parent) as scratch:
        scratch = Path(scratch)
        runtime = registered_archive(client,manifest['native_runtime'],scratch/'runtime.tar.gz',runtime_archive)
        runtime_dir = None
        if fixed_runtime:
            runtime_dir = scratch/'fixed-runtime'
            runtime_dir.mkdir()
            with tarfile.open(runtime,'r:gz') as package:
                members = (member for member in package
                           if member.name.split('/',1)[0] in ('interpreter','modules'))
                package.extractall(runtime_dir,members=members,filter='data')
            if not (runtime_dir/PINNED_PYTHON).is_file():
                raise ValueError('bound runtime has no fixed Python interpreter')
        cache = {}
        for _,spec in parallel_units:
            pin = spec['sha256']
            if pin not in cache:
                cache[pin] = registered_archive(client,spec,scratch/(pin+'.tar.gz'))
        with ProcessPoolExecutor(len(cohorts),mp_context=get_context('spawn')) as pool:
            futures = {pool.submit(run_cohort_ranges,manifest_path,manifest_sha256,cohort,
                                   output/f"{cohort['method']}-{cohort['group']}",admission_record,
                                   runtime,cache[spec['sha256']],max_match_states,runtime_dir):
                       f"{cohort['method']}/{cohort['group']}" for cohort,spec in parallel_units}
            receipts = {}
            if on_block_complete is not None:
                receipts = {output/f"{row['method']}-{row['group']}"/f'draws-{first}-{stop}.json':
                            f"{row['method']}/{row['group']}"
                            for row,_ in parallel_units for first,stop in row['ranges']}
            pending = set(futures)
            while pending:
                _,pending = wait(pending,timeout=2 if receipts else None,return_when=FIRST_COMPLETED)
                for path,cohort in list(receipts.items()):
                    if path.is_file():
                        on_block_complete(cohort,[json.loads(path.read_bytes())])
                        del receipts[path]
            results = {cohort:future.result() for future,cohort in futures.items()}
            if receipts:
                raise ValueError('completed cohort is missing a publication receipt')
    return results


def batch_request(data, index, manifest_sha256):
    if index is None:
        if not isinstance(data,list):
            raise ValueError('a generated batch schedule requires --batch-index')
        return data
    if (not isinstance(data,dict) or data['manifest_sha256'] != manifest_sha256
            or not 0 <= index < len(data['batches'])):
        raise ValueError('batch index or canonical manifest binding differs')
    return data['batches'][index]


def verify_clearml_batch_resources(output, admission_record, manifest_sha256, process_count):
    """Recheck the approved budget inside the assigned worker before downloading inputs."""
    if str(FROZEN) not in sys.path:
        sys.path.insert(0,str(FROZEN))
    from quartet_resources import resources
    from run_native_cluster_bootstrap import require_resource_admission

    admission = require_resource_admission(admission_record,manifest_sha256)
    if admission['execution_route'] != 'qualified_A100_CPU_worker':
        raise ValueError('ClearML bootstrap requires the approved A100 CPU route')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('formal bootstrap requires CUDA to be disabled before process start')
    if not 2 <= process_count <= 4 or process_count > admission['CPU_quota']:
        raise ValueError('ClearML cohort process count exceeds the admitted batch or CPU limit')
    cpu_slots, ram_bytes = resources()
    disk_bytes = shutil.disk_usage(Path(output).absolute().parent).free
    observed = dict(cpu_slots=cpu_slots,ram_available_bytes=ram_bytes,disk_available_bytes=disk_bytes)
    print('NATIVE_BOOTSTRAP_WORKER_RESOURCES',json.dumps(observed,sort_keys=True),flush=True)
    if (cpu_slots < admission['CPU_quota'] or ram_bytes < admission['RAM_bytes']
            or disk_bytes < admission['disk_budget_bytes']):
        raise ValueError('actual ClearML worker headroom is below the approved bootstrap budget')
    return observed


def main(include_m0=False):
    plan_path, output = (PLAN_WITH_M0, OUTPUT_WITH_M0) if include_m0 else (PLAN, OUTPUT)
    work = json.loads(plan_path.read_bytes())
    m4_bytes = M4.read_bytes()
    m0_bytes = M0.read_bytes() if include_m0 else None
    assert work == extend_work_plan(plan(INPUT.read_bytes(),ALIASES.read_bytes()),m4_bytes,m0_addendum=m0_bytes)
    methods = json.loads(INPUT.read_bytes())['methods']
    addenda = {'m4':m4_bytes}
    if m0_bytes:
        addenda['m0'] = m0_bytes
    for method, data in addenda.items():
        audit = json.loads(data)
        comparison = ROOT/f'{method}-official-comparison.json'
        assert audit['source_comparison_sha256'] == digest(comparison)
        methods[method] = audit['rows']
    seqmap_sha = json.loads(ALIASES.read_bytes())['seqmap_sha256']
    base_pins = json.loads((OUT/'trackeval-inputs.json').read_bytes())
    main_readbacks = main_readback_paths()
    c = CoverageReader()
    cache = {}

    def task(id):
        if id not in cache:
            cache[id] = c.get_task(id)
        return cache[id]

    base_task = task(json.loads((OUT/'trackeval-upload.json').read_bytes())['task'])
    assert base_task['status']=='completed'
    base_asset = asset(base_task,'trackeval-inputs')
    trackeval = {g:task(batch['task']) for batch in
                 json.loads((ROOT/'main-trackeval-dispatch.json').read_bytes()) for g in batch['groups']}
    native_worker = task('67c13a9147224aec9419b64d694beb71')
    runtime = asset(task(worker_inputs(native_worker,'INPUT_TASK')),'verified-native-recovery-inputs')
    assert runtime['sha256']==worker_inputs(native_worker,'PACKAGE_SHA')
    jobs = []
    for row in work['jobs']:
        method,g = row['method'],row['group']
        if row['canonical_method']!=method or row['canonical_group']!=g:
            continue
        audit = methods[method][g]
        assert (audit['group'],audit['seed'],audit['delay_ms'])==(g,row['seed'],row['delay_ms'])
        hashes = audit['native_input_sha256'].copy()
        assert hashes.pop(SEQMAP,seqmap_sha)==seqmap_sha
        assert binding(hashes,seqmap_sha)==row['native_input_set_sha256']
        if method == 'main':
            p = ROOT/'formal-cohort-readbacks'/f"seed{row['seed']}-delay{row['delay_ms']}-metrics.json"
            readback = ROOT/'main-trackeval-readbacks'/f'trackeval-{g}.json'
            accepted = json.loads(readback.read_bytes())
            assert trackeval[g]['status']=='completed'
            assert digest(readback)==metadata_for(trackeval[g],f'trackeval-{g}')['hash']
            assert accepted['prior_trackeval_receipt_sha256']==digest(main_readbacks[g])
            assert accepted['input']==base_pins[str(g)] and accepted['native_archive_sha256']==base_asset['sha256']
            archive = base_asset
            files = {f'{destination}/{i:04d}.txt':f'cohort{g}/{role}/{i:04d}.txt'
                     for role,destination in (('pred',PRED),('gt',GT)) for i in range(9)}
            for role,destination in (('pred',PRED),('gt',GT)):
                assert all(base_pins[str(g)]['files'][f'{role}/{i:04d}.txt']==hashes[f'{destination}/{i:04d}.txt']
                           for i in range(9))
            seqmap = dict(asset=runtime,kind='pinned_author_source',sha256=seqmap_sha)
        else:
            p = OUT/method/f'cohort{g}'/'independent-metrics.json'
            rec = json.loads(p.read_bytes())
            assert rec['group']==g and rec['conversion_sha256']==row['conversion_sha256']
            owner = task(rec['task'])
            assert owner['status']=='completed'
            archive = asset(owner,f'cohort{g}-native-files')
            assert archive['sha256']==rec['archive_sha256']
            assert metadata_for(owner,f'cohort{g}-native-receipt')['hash']==rec['receipt_sha256']
            if method in addenda:
                assert archive['sha256']==audit['formal_archive_sha256']
            files = {name:f'formal/{name}' for name in hashes}
            seqmap = dict(kind='native_archive_member',member=f'formal/{SEQMAP}',sha256=seqmap_sha)
        assert digest(p)==row['formal_metric_receipt_sha256']
        metrics=json.loads(p.read_bytes())
        assert (metrics['seed'],metrics['delay_ms'],metrics['frames'],metrics['sequences'])==(
            row['seed'],row['delay_ms'],1993,9)
        jobs.append(dict(**row,archive=archive,member_paths=files,sequence_map=seqmap,
            native_input_hashes={SEQMAP:seqmap_sha,**hashes},formal_report_sha256=metrics['report_sha256']))
    assert len(jobs)==work['canonical_executions']
    state=dict(observed_at=datetime.now().astimezone().isoformat(),work_plan_sha256=digest(plan_path),
        frozen_draws_plan_sha256=work['frozen_draws_plan_sha256'],input_cohorts=work['authoritative_inputs'],
        canonical_cohorts=len(jobs),asset_count=len({r['archive']['sha256'] for r in jobs}),
        native_runtime=runtime,jobs=jobs,formal_draws_executed=0)
    with NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
        json.dump(state,stream,indent=2);stream.write('\n')
    Path(stream.name).replace(output)
    print(output,len(jobs),state['asset_count'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-m0', action='store_true')
    parser.add_argument('--stage', nargs=2, metavar=('METHOD','GROUP'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--runtime-archive', type=Path)
    parser.add_argument('--input-archive', type=Path)
    parser.add_argument('--run-range', nargs=2, type=int, metavar=('START','STOP'))
    parser.add_argument('--run-batch', type=Path)
    parser.add_argument('--batch-sha256')
    parser.add_argument('--batch-index', type=int)
    parser.add_argument('--publish-clearml', action='store_true')
    parser.add_argument('--resource-admission', nargs=2, metavar=('PATH','SHA256'))
    parser.add_argument('--max-match-states', type=int)
    parser.add_argument('--reuse-staged', action='store_true')
    args = parser.parse_args()
    if bool(args.run_range or args.run_batch) != bool(args.resource_admission):
        parser.error('range and batch execution require --resource-admission')
    if args.batch_index is not None and not args.run_batch:
        parser.error('--batch-index requires --run-batch')
    if args.batch_sha256 and not args.run_batch:
        parser.error('--batch-sha256 requires --run-batch')
    if args.publish_clearml and (not args.run_batch or not args.batch_sha256):
        parser.error('--publish-clearml requires --run-batch and --batch-sha256')
    if args.run_batch and (args.stage or args.run_range or args.input_archive):
        parser.error('--run-batch supplies its own cohorts, ranges and input archives')
    if args.max_match_states is not None and (not (args.run_range or args.run_batch) or args.max_match_states <= 0):
        parser.error('a positive --max-match-states is supported only with range or batch execution')
    if args.reuse_staged and (not args.run_range or args.runtime_archive or args.input_archive):
        parser.error('--reuse-staged requires --run-range without archive paths')
    manifest = OUTPUT_WITH_M0 if args.include_m0 else OUTPUT
    if args.run_batch:
        if not args.output or not args.manifest_sha256:
            parser.error('--run-batch requires --output and --manifest-sha256')
        admission = dict(zip(('path','sha256'),args.resource_admission,strict=True))
        batch_data = (checked_json(args.run_batch,args.batch_sha256,'formal bootstrap schedule')
                      if args.batch_sha256 else json.loads(args.run_batch.read_bytes()))
        cohorts = batch_request(batch_data,args.batch_index,args.manifest_sha256)
        publish = None
        client = CoverageReader()
        if args.publish_clearml:
            from functools import partial
            from clearml import Task
            from native_bootstrap_block_artifacts import publish_cohort, publish_qualification
            from stage_native_bootstrap_resampled_qualification import require_live_qualification

            if Task.running_locally():
                parser.error('--publish-clearml requires an assigned ClearML worker task')
            observed = verify_clearml_batch_resources(args.output,admission,args.manifest_sha256,len(cohorts))
            bound_manifest,_ = select_batch(manifest,args.manifest_sha256,cohorts,observed['cpu_slots'])
            proof = require_live_qualification(client,bound_manifest['native_runtime']['sha256'])
            task = Task.init(auto_connect_frameworks=False)
            qualification_sha256 = publish_qualification(task,proof)
            publish = partial(publish_cohort,task,qualification_sha256=qualification_sha256)
        result = run_registered_batch(client,manifest,args.manifest_sha256,
                                      cohorts,args.output,admission,
                                      runtime_archive=args.runtime_archive,max_match_states=args.max_match_states,
                                      on_block_complete=publish,fixed_runtime=args.publish_clearml)
        print(json.dumps(result,sort_keys=True),flush=True)
    elif args.stage:
        if not args.output or not args.manifest_sha256:
            parser.error('--stage requires --output and --manifest-sha256')
        method, group = args.stage
        client = CoverageReader()
        inputs = dict(runtime_archive=args.runtime_archive,input_archive=args.input_archive)
        if args.run_range:
            admission = dict(zip(('path','sha256'),args.resource_admission,strict=True))
            receipt = run_registered_range(client,manifest,args.manifest_sha256,method,int(group),
                                           args.output,*args.run_range,admission,
                                           max_match_states=args.max_match_states,
                                           reuse_staged=args.reuse_staged,**inputs)
        else:
            receipt = stage_canonical_job(client,manifest,args.manifest_sha256,method,int(group),
                                          args.output,**inputs)
        print(json.dumps(receipt,sort_keys=True),flush=True)
    else:
        if args.output or args.manifest_sha256 or args.runtime_archive or args.input_archive or args.run_range:
            parser.error('staging and range options require --stage')
        main(args.include_m0)
