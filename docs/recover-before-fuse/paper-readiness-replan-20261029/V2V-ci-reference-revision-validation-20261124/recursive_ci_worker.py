"""Four independent physical GPU lanes for the isolated 34/43 reference study."""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from urllib.parse import urlsplit
import zipfile

import requests
from clearml import Task
from clearml.backend_api.session import Session


LANES = {'34-candidate': (34, 'candidate'), '43-candidate': (43, 'candidate'),
         '34-independent': (34, 'independent'), '43-independent': (43, 'independent')}
LAST_BLOCK = """        results = run_native_replays(root, slots, env)
        records = register_replay_artifacts(task, root, results)
        if any(r.get('exit_code') != 0 or r.get('seal_exit_code') != 0 or r.get('registration_error')
               for r in records.values()):
            raise RuntimeError('One or more slots failed. See per-unit artifacts.')
"""


def adapt_source(source, worker_sets):
    assert hashlib.sha256(source).hexdigest() == '991fc8dbd4578c21d0f4f2e7ceaef51d20a87777b9c76389c7c958c9dcbc9dab'
    txt = source.decode()
    existing, = [ln for ln in txt.splitlines() if ln.startswith('        worker_sets = ')]
    assert ast.literal_eval(existing.split('=', 1)[1].strip()) == {next(iter(worker_sets)): next(iter(worker_sets.values()))}
    substitutions = [(existing, '        worker_sets = ' + repr(worker_sets)),
                     ('        numbers = (77, 78, 79, 80)', '        numbers = ' + repr(tuple(LANES))),
                     (LAST_BLOCK, '        run_revision_study(task, root, slots, env, run_slots)\n')]
    for old, new in substitutions:
        assert txt.count(old) == 1
        txt = txt.replace(old, new)
    compile(txt, 'isolated-four-lane-replay.py', 'exec')
    return txt.encode()


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_python(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checked_upload(task, key, path):
    size, sha = path.stat().st_size, checksum(path)
    assert size > 0 and task.upload_artifact(key, path, wait_on_upload=True)
    current = Task.get_task(task_id=task.id).artifacts[key]
    assert (current.size, current.hash) == (size, sha)
    return dict(task=task.id, key=key, bytes=size, sha256=sha)


def upload_report(task, key, root, document):
    loc = root / (key + '.json')
    with loc.open('x') as stream:
        json.dump(document, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write('\n')
    return checked_upload(task, key, loc)


def prepare_sources(root, support):
    work = root / 'recursive-ci-study'
    work.mkdir()
    b = base64.b64decode(PACKAGE, validate=True)
    assert hashlib.sha256(b).hexdigest() == PACKAGE_SHA
    with zipfile.ZipFile(io.BytesIO(b)) as archive:
        assert len(archive.namelist()) == len(FILES) and set(archive.namelist()) == set(FILES)
        for name, pin in FILES.items():
            assert Path(name).name == name
            data = archive.read(name)
            assert len(data) == pin['bytes'] and hashlib.sha256(data).hexdigest() == pin['sha256']
            with (work / name).open('xb') as out:
                out.write(data)
    tool = load_python('ci_study_driver_builder', work / 'recursive_ci_trajectory.py')
    original = support / 'run_original_sequence_replay_candidate.py'
    modified = work / 'isolated-recursive-ci-driver.py'
    with modified.open('xb') as f:
        f.write(tool.build_driver(original.read_bytes()))
    for pin, path in ((tool.INVENTORY, support/'execution-units.json'), (tool.MANIFEST, root/'runtime-output-prefilter-manifest.json')):
        assert checksum(path) == pin
    return work, original, modified


def last_checkpoint(path):
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size-2048))
        lines = stream.read().splitlines()
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and 'ordinal' in row:
            return row['ordinal'], row.get('committed'), row['ci_calls'], row['trigger_calls']
    return None


def archive_lane(task, root, label, lane, result):
    out = root / label
    unit, mode = lane
    key = f'ci-revision-unit{unit}-{mode}'
    log = root / 'lane-logs' / ('unit' + label + '.log')
    records = dict(unit=unit, mode=mode, exit_code=result.get('exit_code'), gpu_uuid=result['gpu_uuid'], archive=None)
    if log.is_file() and log.stat().st_size:
        records['log'] = checked_upload(task, key+'-log', log)
    if out.is_dir():
        if (out/'ci-trajectory-summary.json').is_file():
            records['trace'] = checked_upload(task, key+'-trajectory', out/'ci-trajectory-summary.json')
        partial = result.get('exit_code') != 0
        archive = root / (label + ('-partial.tar.gz' if partial else '-complete.tar.gz'))
        with tarfile.open(archive, 'x:gz', compresslevel=1) as bundle:
            for p in sorted(out.rglob('*')):
                assert not p.is_symlink()
                if p.is_file():
                    bundle.add(p, arcname=str(p.relative_to(out)), recursive=False)
        records['archive'] = checked_upload(task, key+('-partial-archive' if partial else '-cold-replay-archive'), archive)
    return records


def run_revision_study(task, root, slots, env, run_slots):
    support = root / 'continuation'
    work, original, modified = prepare_sources(root, support)
    plan = json.loads((work/'validation-plan.json').read_bytes())
    cases = {u['unit']: u for u in plan['units']}
    assert [label for label, _ in slots] == list(LANES) and len({card for _,card in slots}) == 4
    jobs = []
    for label, card in slots:
        n, mode = LANES[label]
        outdir = work / label
        assert not outdir.exists()
        jobs.append(dict(unit=label, gpu_uuid=card, command=[
            sys.executable, '-I', str(work/'recursive_ci_trajectory.py'), mode, str(original), str(modified),
            '--runtime', str(root/'runtime'), '--runtime-manifest', str(root/'runtime-output-prefilter-manifest.json'),
            '--runtime-manifest-sha256', FROZEN_RUNTIME, '--units', str(support/'execution-units.json'),
            '--units-sha256', INVENTORY_SHA, '--inputs', str(root), '--device', 'cuda:0',
            '--output', str(outdir), '--unit-index', str(n), '--execute']))
    proof = dict(worker=os.environ['CLEARML_WORKER_ID'], lanes=slots, scope='cold isolated recursive CI trajectories',
                 sample_task=SAMPLE_TASK, sample_sha256=SAMPLE_RESULT_SHA, package_sha256=PACKAGE_SHA,
                 scientific_base_sha256=EFFECTIVE_PIN, executed_base_sha256=STUDY_PIN,
                 original_driver_sha256=checksum(original), isolated_driver_sha256=checksum(modified),
                 runtime_manifest_sha256=FROZEN_RUNTIME, full_unit_acceptance=False)
    binding = upload_report(task, 'ci-revision-cold-lane-bindings', work, proof)
    print('cold replay lanes', [(label, card) for label, card in slots], flush=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(run_slots, jobs, work/'lane-logs',
                                 dict(env, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
        last = {}
        while not future.done():
            try:
                future.result(timeout=45)
            except TimeoutError:
                for label in LANES:
                    position = last_checkpoint(work/label/'ci-event-counts.jsonl')
                    if position is not None and last.get(label) != position:
                        print('cold replay',label,'event',position[0],'committed',position[1],'CI calls',position[2],'corrections',position[3],flush=True)
                        last[label] = position
        result = future.result()
    assert set(result) == set(LANES)
    records, pairs, errors = {}, {}, []
    for label, value in LANES.items():
        try:
            records[label] = archive_lane(task, work, label, value, result[label])
        except Exception as exc:
            errors.append(dict(lane=label,phase='artifact',error=str(exc)))
    comparator = load_python('compare_ci_trajectories', work/'compare_recursive_ci_trajectories.py')
    for n in (34,43):
        labels = [f'{n}-candidate', f'{n}-independent']
        if any(k not in records or not records[k].get('archive') or records[k]['exit_code'] != 0 for k in labels):
            errors.append(dict(unit=n,phase='replay',error='Both complete trajectories are required'))
            continue
        try:
            summary = comparator.compare_finished(n, work/labels[0], work/labels[1], cases[n])
            report = dict(numerical_comparison=summary, lanes={k:records[k] for k in labels}, source_binding=binding,
                          sample_task=SAMPLE_TASK, sample_sha256=SAMPLE_RESULT_SHA, full_unit_acceptance=False)
            pairs[str(n)] = upload_report(task, f'ci-revision-unit{n}-paired-cold-replays', work, report)
        except Exception as exc:
            errors.append(dict(unit=n,phase='comparison',error_type=type(exc).__name__,error=str(exc)))
    upload_report(task, 'ci-revision-four-lane-outcome', work, dict(lanes=records, pairs=pairs, errors=errors,
                  all81_consistency_proven=False, full_unit_acceptance=False))
    task.flush(wait_for_uploads=True)
    if errors:
        raise RuntimeError(str(errors))


def execute_scientific_base(source):
    assert hashlib.sha256(source).hexdigest() == EFFECTIVE_PIN
    adapted = adapt_source(source, WORKER_SETS)
    assert hashlib.sha256(adapted).hexdigest() == STUDY_PIN
    exec(compile(adapted, 'isolated-four-lane-replay.py', 'exec'),
         {'__name__':'__main__', 'run_revision_study':run_revision_study})


def main():
    global SAMPLE_RESULT_SHA
    assert __debug__ and sys.platform == 'linux' and os.environ['CLEARML_WORKER_ID'] in WORKER_SETS
    SAMPLE_RESULT_SHA = verify_predecessor()
    loader = Task.get_task(task_id=LOADER_TASK).data.script.diff
    assert hashlib.sha256(loader.encode()).hexdigest() == LOADER_PIN
    final = '    exec(compile(source, "four-card-production.py", "exec"), {"__name__": "__main__"})'
    assert loader.count(final) == 1
    # Preserve the published authenticated download and every intermediate digest assertion.
    # Its last operation passes the fully verified scientific source to the isolated study.
    adapted = loader.replace(final, '    execute_scientific_base(source)')
    exec(compile(adapted,'registered-5090-source-loader.py','exec'),
         {'__name__':'__main__','execute_scientific_base':execute_scientific_base})


if __name__ == '__main__':
    main()

