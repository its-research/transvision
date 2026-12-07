"""Qualify matching reuse on full M4 cohorts with frozen repeated-sequence draws."""
import ast
import fcntl
import hashlib
import inspect
import json
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from collect_native_clearml import OUT

from stage_native_bootstrap_reuse_qualification import (
    CANDIDATE, GROUPS, PARENT, ROOT, CoverageReader, bind_references,
    idle_queue, metadata_for, once, prepare_candidate_worker,
    register_derived_task, require_batch, worker_inputs,
)
from materialize_native_cluster_draw import materialize, verified_source
from native_draw_overlap_cache import NativeDrawOverlapCache
from native_score_history import NativeScoreHistory
from qualify_native_draw_metric_reuse import read_original

REGISTRY = ROOT / 'native-bootstrap-resampled-qualification.json'
DRAW_INDEX = {2: 0, 3: 1}

DRAW_BACKEND = '''
from collections import Counter
from itertools import repeat
from tempfile import TemporaryDirectory
from time import perf_counter

DRAW_SPECS = {specs!r}
PRED = Path('AB3DMOT/results/v2v4real/rbf_vehicle/data_0')
GT = Path('AB3DMOT/scripts/KITTI/v2v4real_val_label')
digest = sha

{helpers}

def backend(source, work):
    work = Path(work).resolve()
    source = Path(source).resolve()
    group = int(work.parent.name.removeprefix('cohort'))
    spec = DRAW_SPECS[group]
    order = spec['sequence_order']
    verified_source(work, spec['native_input_hashes'])
    caches = []

    def overlap_cache(native, original):
        cache = NativeDrawOverlapCache(native, original)
        caches.append(cache)
        return cache

    print('NATIVE_DRAW_PHASE matching_reuse', flush=True)
    started = perf_counter()
    (candidate,), states = candidates(load_native(source), work, [order],
                                      overlap_cache=overlap_cache, score_history=NativeScoreHistory)
    matching_seconds = perf_counter() - started
    (cache,) = caches
    print('NATIVE_DRAW_PHASE author_reference', flush=True)
    started = perf_counter()
    with TemporaryDirectory(prefix='author-draw-', dir=work.parent) as temporary:
        author_work = Path(temporary) / 'draw'
        materialize(work, author_work, order, spec['native_input_hashes'])
        command = [sys.executable, '-c',
                   "import runpy,sys; runpy.run_path(sys.argv[1])['read_original'](sys.argv[2],sys.argv[3])",
                   str(Path(__file__).resolve()), str(source), str(author_work)]
        subprocess.run(command, check=True, env=dict(os.environ,PYTHONUNBUFFERED='1'))
        author = json.loads((author_work/'original.json').read_bytes())
    reference_seconds = perf_counter() - started
    assert author == candidate
    write_json(work/'bootstrap-resampled-control.json',
               dict(spec=spec, sequence_states=states, candidate=candidate, author=author,
                    overlap_cache=dict(cache.counts), matching_seconds=matching_seconds,
                    reference_seconds=reference_seconds, score_history=True))
    write_json(work/'backend-result.json', {{'metrics': dict(zip(KEYS,
        (float.fromhex(x) for x in candidate['metrics']), strict=True)),
        'runtime': {{name: importlib.metadata.version(name)
                     for name in ('numpy','scipy','numba','matplotlib')}}}})
    print('NATIVE_DRAW_PHASE exact_comparison_complete', flush=True)
'''

PUBLISH = '''
        proof = json.loads((base/'formal/bootstrap-resampled-control.json').read_bytes())
        assert proof['candidate'] == proof['author']
        proof.update(group=g, task=task.id, runtime_package_sha256=PACKAGE_SHA,
                     converted_manifest_sha256=spec[str(g)]['manifest'],
                     formal_draws_executed=0)
        output = root/f'bootstrap-resampled-{g}.json'
        output.write_text(json.dumps(proof,indent=2)+'\\n')
        assert task.upload_artifact(f'bootstrap-resampled-{g}',output,wait_on_upload=True)
        native_log('BOOTSTRAP_RESAMPLED_COMPLETE',g,proof['spec']['draw_index'])
'''


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def draw_specs():
    bundle = json.loads((ROOT/'native-bootstrap-canonical-remote-inputs.json').read_bytes())
    plan_bytes = (CANDIDATE/'frozen-draws-plan.json').read_bytes()
    plan = json.loads(plan_bytes)
    assert digest(plan_bytes) == bundle['frozen_draws_plan_sha256']
    path = CANDIDATE/'shared-sequence-draws.npy'
    assert digest(path.read_bytes()) == plan['files'][path.name]
    plan_draws = np.load(path, allow_pickle=False)
    assert plan_draws.shape == (10000, 9)
    jobs = {row['canonical_group']:row for row in bundle['jobs'] if row['canonical_method']=='m4'}
    return {g: dict(draw_index=index, sequence_order=plan_draws[index].tolist(),
                    native_input_hashes=jobs[g]['native_input_hashes'],
                    shared_draw_plan_sha256=jobs[g]['shared_draw_plan_sha256'])
            for g,index in DRAW_INDEX.items()}


def worker_program(parent, references, specs):
    code = prepare_candidate_worker(parent, references)
    line = next(line for line in code.splitlines() if line.startswith('NATIVE_IOU_HOOK='))
    hook = ast.literal_eval(line.partition('=')[2])
    author = once(inspect.getsource(read_original),'evaluator.load_native(source)','load_native(source)')
    author = once(author, "    native = load_native(source)", "    work = Path(work)\n    native = load_native(Path(source))")
    runtime_helpers = (verified_source, materialize, NativeDrawOverlapCache, NativeScoreHistory)
    helpers = '\n\n'.join([*(inspect.getsource(part) for part in runtime_helpers), author])
    hook = hook[:hook.index('\ndef backend(')] + DRAW_BACKEND.format(specs=specs, helpers=helpers)
    compile(hook, 'native-bootstrap-resampled-hook.py', 'exec')
    code = once(code,line,f'NATIVE_IOU_HOOK={hook!r}')
    code = once(code, "task_name='V2V M4 bootstrap sequence matching reuse qualification'",
                "task_name='V2V M4 resampled matching reuse qualification'")
    start = code.index('        from struct import pack\n',code.index('    def run_case'))
    end = code.index('    with ThreadPoolExecutor(2)',start)
    code = code[:start] + PUBLISH + code[end:]
    code = once(code, "thresholds=re.findall(r'confidence threshold [-.0-9]+, recall ([.0-9]+)',text)",
                "phase=re.findall(r'NATIVE_DRAW_PHASE (.+)',text)\n"
                "                progress_text=text.rpartition('NATIVE_DRAW_PHASE ')[2]\n"
                "                thresholds=re.findall(r'confidence threshold [-.0-9]+, recall ([.0-9]+)',progress_text)")
    code = once(code, "current=(status.exists(),len(thresholds),thresholds[-1:] or [])",
                "current=(phase[-1:] or [],len(thresholds),thresholds[-1:] or [])")
    compile(code, 'native-bootstrap-resampled-worker.py', 'exec')
    return code


def collect(client, task, row):
    result = {}
    published = {asset['key'] for asset in task.get('execution',{}).get('artifacts',[])}
    existing = row.get('independent_readbacks',{})
    for g in GROUPS:
        key = f'bootstrap-resampled-{g}'
        if key not in published:
            continue
        art = metadata_for(task, key)
        previous = existing.get(str(g))
        if previous and previous['sha256'] == art['hash']:
            result[str(g)] = previous
            continue
        raw = client.read_artifact(art)
        assert art['hash'] == digest(raw) and art['content_size'] == len(raw)
        proof = json.loads(raw)
        assert proof['group'] == g and proof['task'] == task['id']
        assert proof['spec'] == row['draw_specs'][str(g)]
        assert proof['runtime_package_sha256'] == row['runtime_package_sha256']
        assert proof['converted_manifest_sha256'] == row['converted_manifests'][str(g)]
        assert proof['formal_draws_executed'] == 0
        assert proof['candidate'] == proof['author'] and len(proof['author']['metrics']) == 3
        assert len(proof['author']['rows']) > 2 and proof['sequence_states'] > 0
        result[str(g)] = dict(sha256=art['hash'],thresholds=len(proof['author']['rows'])-2,
                              draw_index=proof['spec']['draw_index'],metrics=proof['author']['metrics'])
        if row.get('iou_reuse'):
            cache = proof['overlap_cache']
            assert all(type(cache[name]) is int and cache[name] > 0
                       for name in ('original_calls','hits','matrix_bytes'))
            result[str(g)].update(overlap_cache=cache, matching_seconds=proof['matching_seconds'],
                                  reference_seconds=proof['reference_seconds'])
        if row.get('score_history'):
            assert proof['score_history'] is True
            result[str(g)]['score_history'] = True
    return result


def require_live_qualification(client, runtime_sha256):
    """Reopen both real comparison receipts before formal ClearML execution."""
    if not REGISTRY.is_file():
        raise ValueError('native bootstrap qualification has no recorded task')
    raw = REGISTRY.read_bytes()
    row = json.loads(raw)
    task = client._api('tasks.get_by_id', {'task':row['task']})['task']
    if task['status'] != 'completed' or row.get('qualification_complete') is not True:
        raise ValueError('both native resampled comparisons must pass before formal execution')
    if (task['id'] != row['task'] or task['parent'] != PARENT
            or digest(task['script']['diff'].encode()) != row['program_sha256']
            or row['runtime_package_sha256'] != runtime_sha256):
        raise ValueError('native resampled qualification program or runtime does not match')
    staged = row['independent_readbacks']
    fresh = collect(client,task,dict(row,independent_readbacks={}))
    if fresh != staged or set(fresh) != {str(g) for g in GROUPS}:
        raise ValueError('native resampled qualification receipts did not pass fresh readback')
    return {'task':task['id'],'registry_sha256':digest(raw),
            'archive_sha256':{group:receipt['sha256'] for group,receipt in fresh.items()}}


def save(row):
    with NamedTemporaryFile(mode='w',dir=ROOT,delete=False) as stream:
        json.dump(row,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(REGISTRY)


def manage(client, queue=None, *, register=False):
    if not register and not REGISTRY.exists():
        return None
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if REGISTRY.exists():
            row = json.loads(REGISTRY.read_bytes())
            task = client._api('tasks.get_by_id', {'task':row['task']})['task']
            assert task['parent'] == PARENT
            if register and task['status'] == 'created' and not row.get('score_history'):
                parent = client.get_task(PARENT)
                specs = draw_specs()
                assert json.loads(json.dumps(specs)) == row['draw_specs']
                code = worker_program(parent, bind_references(client,parent), specs)
                if task['script']['diff'] != code:
                    assert digest(task['script']['diff'].encode()) == row['program_sha256']
                    require_batch(dict(task, script=dict(task['script'],diff=code)))
                    client._api('tasks.edit', {'task':task['id'], 'script':dict(task['script'],diff=code)})
                    task = client.get_task(task['id'])
                if task['status'] == 'created' and task['script']['diff'] == code:
                    row.update(program_sha256=digest(code.encode()), iou_reuse=True, score_history=True,
                               observed_at=datetime.now().astimezone().isoformat())
                    save(row)
            assert digest(task['script']['diff'].encode()) == row['program_sha256']
        else:
            parent = client.get_task(PARENT)
            assert parent['status'] == 'completed'
            specs = draw_specs()
            code = worker_program(parent,bind_references(client,parent),specs)
            pin = digest(code.encode())
            task = register_derived_task(client,parent,f'V2V M4 frozen draws 0 and 1 reference qualification {pin[:12]}',
                'native-bootstrap-resampled-worker.py',code)
            require_batch(task)
            assert task['status'] == 'created'
            manifests = {g:digest((OUT/'m4'/f'cohort{g}'/'converted/manifest.json').read_bytes())
                         for g in GROUPS}
            row = dict(task=task['id'],program_sha256=pin,draw_specs=specs,iou_reuse=True,score_history=True,
                       runtime_package_sha256=worker_inputs(parent,'PACKAGE_SHA'),
                       converted_manifests=manifests)
        previous = row.copy()
        released = queue is not None and task['status'] == 'created'
        if released:
            require_batch(task)
            client._api('tasks.enqueue',{'task':task['id'],'queue':queue['id']})
            task = client.get_task(task['id'])
            row['queue'] = queue['name']
        row.update(status=task['status'],worker=task.get('last_worker'))
        if task['status'] in ('in_progress','completed','failed','stopped'):
            readbacks = collect(client,task,row)
            row['independent_readbacks'] = readbacks
            row['qualification_complete'] = (
                task['status'] == 'completed' and set(readbacks) == {str(g) for g in GROUPS})
        if row != previous:
            row['observed_at'] = datetime.now().astimezone().isoformat()
            save(row)
        if register or released:
            return row


if __name__ == '__main__':
    client = CoverageReader()
    row = manage(client, register=True)
    print(row['task'],row['status'])
    if (queue := idle_queue(client)) and row['status'] == 'created':
        row = manage(client,queue)
        print(row['task'],row['status'])
