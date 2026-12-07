"""Stage full-cohort matching-reuse controls against existing M4 formal receipts."""
from datetime import datetime
import argparse
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from struct import pack

from collect_native_clearml import CoverageReader, OUT, metadata_for
from dispatch_native_learned_ci import idle_queue
from dispatch_native_m1_readback import worker_inputs
from prepare_control_census import register_derived_task
from stage_native_iou_qualification import GROUPS, PARENT, once, prepare_worker, reference_receipts
from v2v_worker_batch import require_batch

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT/'native-bootstrap-reuse-full-qualification.json'
CANDIDATE = ROOT.parents[1]/'K-v2v-native-cluster-bootstrap-20261012'
sys.path.insert(0, str(CANDIDATE))
from qualify_native_draw_metric_reuse import COUNTS, KEYS, candidates, instrument_overlaps, ordered_overlap_total
from qualify_native_draw_threshold_plan import packed

HOOK = """
import ast
from copy import copy
from itertools import chain
from struct import pack
import numpy as np

COUNTS={counts!r}
KEYS={keys!r}
{functions}

def backend(source, work):
    native = load_native(source)
    work = Path(work).absolute()
    reports, misses = candidates(native, work, [list(range(9))])
    (report,) = reports
    write_json(work/'bootstrap-control.json', dict(report=report, sequence_states=misses))
    write_json(work/'backend-result.json', {{'metrics': dict(zip(KEYS,
        (float.fromhex(x) for x in report['metrics']), strict=True)),
        'runtime': {{n: importlib.metadata.version(n) for n in ('numpy','scipy','numba','matplotlib')}}}})

"""

COMPARE = r"""
        from struct import pack

        expected = REFERENCE[g]
        control = json.loads((base/'formal/bootstrap-control.json').read_bytes())
        raw_rows = control['report']['rows'][1:-1]
        sweep = []
        for values, counts in raw_rows:
            threshold, recall, _, motp, _ = map(float.fromhex, values)
            gt, tp, fp, fn, switches = counts
            sweep.append(dict(confidence=f'{threshold:.6f}', recall=f'{recall:.6f}',
                TP=tp, FP=fp, FN=fn, IDS=switches, MOTP=f'{motp:.4f}', GT=gt))
        assert len(sweep) == expected['threshold_rows']
        sweep_hash = hashlib.sha256(json.dumps(sweep,sort_keys=True).encode()).hexdigest()
        assert sweep_hash == expected['sweep_projection_sha256']
        assert report['metrics'].keys() == expected['metrics'].keys()
        assert all(pack('>d', value)==pack('>d', expected['metrics'][key])
                   for key,value in report['metrics'].items())
        assert type(control['sequence_states']) is int and 0 < control['sequence_states'] <= (len(sweep)+2)*9
        proof = dict(group=g, task=task.id, metrics=report['metrics'], sweep_projection_sha256=sweep_hash,
                     sequence_states=control['sequence_states'], frames=1993, sequences=9,
                     runtime_package_sha256=PACKAGE_SHA, candidate_wrapper_sha256=digest(root/'native.py'),
                     converted_manifest_sha256=spec[str(g)]['manifest'], formal_reference=expected,
                     validation_order=list(range(9)), formal_draws_executed=0)
        output = root/f'bootstrap-reuse-qualification-{g}.json'
        output.write_text(json.dumps(proof,indent=2)+'\n')
        assert task.upload_artifact(f'bootstrap-reuse-qualification-{g}',output,wait_on_upload=True)
        native_log('BOOTSTRAP_REUSE_QUALIFICATION_COMPLETE',g,control['sequence_states'])
"""


def bind_references(client, parent):
    pinned = reference_receipts(client, parent)
    for group, reference in pinned.items():
        counts = json.loads((OUT/'m4'/f'cohort{group}'/'independent-operating-counts.json').read_bytes())
        sweep = []
        for row in counts['sweep']:
            keys = ('confidence', 'recall', 'TP', 'FP', 'FN', 'IDS', 'MOTP')
            sweep.append({**{k:row[k] for k in keys}, 'GT':row['TP']+row['FN']})
        reference['registered_conversion_archive_sha256'] = worker_inputs(parent,'CONVERTED')[group]['sha256']
        reference['sweep_projection_sha256'] = hashlib.sha256(json.dumps(sweep,sort_keys=True).encode()).hexdigest()
    return pinned


def prepare_candidate_worker(parent, references):
    candidate = inspect.getsource(candidates)
    line = '            rows.append(row)\n'
    candidate = once(candidate, line, line+
        "            print(f'confidence threshold {threshold:.6f}, recall {recall:.6f}', flush=True)\n")
    hook = HOOK.format(counts=COUNTS, keys=KEYS, functions='\n\n'.join(
        [inspect.getsource(packed), inspect.getsource(instrument_overlaps),
         inspect.getsource(ordered_overlap_total), candidate]))
    compile(hook,'bootstrap-reuse-hook.py','exec')
    code = prepare_worker(parent, references)
    hook_line = next(line for line in code.splitlines() if line.startswith('NATIVE_IOU_HOOK='))
    code = once(code,hook_line,f'NATIVE_IOU_HOOK={hook!r}')
    code = once(code,"task_name='V2V M4 IoU reuse qualification'",
        "task_name='V2V M4 bootstrap sequence matching reuse qualification'")
    start = code.index('        from struct import pack\n',code.index('    def run_case'))
    end = code.index('    with ThreadPoolExecutor(2)',start)
    code = code[:start]+COMPARE+code[end:]
    compile(code,'native-bootstrap-matching-reuse-qualification-worker.py','exec')
    return code


def save(row):
    with NamedTemporaryFile(mode='w',dir=REGISTRY.parent,delete=False) as stream:
        json.dump(row,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(REGISTRY)


def collect(client, task, row):
    evidence = dict(row.get('independent_readbacks', {}))
    registered = {a['key'] for a in task['execution'].get('artifacts', [])}
    for group in GROUPS:
        key = f'bootstrap-reuse-qualification-{group}'
        if str(group) in evidence or key not in registered:
            continue
        metadata = metadata_for(task, key)
        raw = client.read_artifact(metadata)
        assert len(raw) == metadata['content_size'] and hashlib.sha256(raw).hexdigest() == metadata['hash']
        proof = json.loads(raw)
        ref = row['references'][str(group)]
        assert proof['task'] == task['id'] and proof['group'] == group
        assert proof['formal_reference'] == ref
        assert proof['sweep_projection_sha256'] == ref['sweep_projection_sha256']
        assert proof['frames'] == 1993 and proof['sequences'] == 9
        assert proof['validation_order'] == list(range(9)) and proof['formal_draws_executed'] == 0
        assert 0 < proof['sequence_states'] <= (ref['threshold_rows'] + 2) * 9
        assert proof['runtime_package_sha256'] == row['asset_sha256']
        folder = OUT/'m4'/f'cohort{group}'/'converted/manifest.json'
        assert proof['converted_manifest_sha256'] == hashlib.sha256(folder.read_bytes()).hexdigest()
        assert proof['metrics'].keys() == ref['metrics'].keys()
        assert all(pack('>d',v) == pack('>d',ref['metrics'][k]) for k,v in proof['metrics'].items())
        evidence[str(group)] = dict(sha256=metadata['hash'],receipt=proof)
    assert len({v['receipt']['candidate_wrapper_sha256'] for v in evidence.values()}) <= 1
    return evidence


def advance(client, queue=None):
    if not REGISTRY.exists():
        return None
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        row = json.loads(REGISTRY.read_bytes())
        previous = row.copy()
        task = client.get_task(row['task'])
        assert task['parent'] == PARENT and row['groups'] == GROUPS
        assert hashlib.sha256(task['script']['diff'].encode()).hexdigest() == row['program_sha256']
        released = task['status'] == 'created' and queue is not None
        if released:
            require_batch(task)
            client._api('tasks.enqueue', {'task':task['id'],'queue':queue['id']})
            task = client.get_task(task['id'])
            row['queue'] = queue['name']
        row.update(status=task['status'],worker=task.get('last_worker'))
        if (task['status'] in ('in_progress', 'completed') and 'qualification_error' not in row
                and not row.get('qualification_complete')):
            try:
                evidence = collect(client, task, row)
                if evidence:
                    row['independent_readbacks'] = evidence
                    row['qualification_complete'] = set(evidence) == {str(g) for g in GROUPS}
            except (AssertionError, KeyError, TypeError, ValueError) as error:
                row['qualification_error'] = str(error) or type(error).__name__
        if row != previous:
            row['observed_at'] = datetime.now().astimezone().isoformat()
            save(row)
        return row if released else None


def main(advance_registered):
    client = CoverageReader()
    if advance_registered:
        advance(client,idle_queue(client))
        row = json.loads(REGISTRY.read_bytes())
        print(row['task'],row['status'],row.get('worker'),flush=True)
        return
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if REGISTRY.exists():
            row = json.loads(REGISTRY.read_bytes())
            task = client.get_task(row['task'])
            assert task['parent'] == PARENT and row['groups'] == GROUPS
            pin = hashlib.sha256(task['script']['diff'].encode()).hexdigest()
            assert row['program_sha256'] == pin
        else:
            parent = client.get_task(PARENT)
            assert parent['status'] == 'completed'
            references = bind_references(client,parent)
            code = prepare_candidate_worker(parent,references)
            pin = hashlib.sha256(code.encode()).hexdigest()
            task = register_derived_task(client,parent,f'V2V M4 bootstrap matching reuse validation 2 3 {pin[:12]}',
                                         'native-bootstrap-reuse-qualification-worker.py',code)
            require_batch(task)
            assert task['status'] == 'created'
            row = dict(observed_at=datetime.now().astimezone().isoformat(),task=task['id'],status=task['status'],
                       groups=GROUPS,program_sha256=pin,references=references,
                       asset_sha256=worker_inputs(parent,'PACKAGE_SHA'),formal_draws_executed=0)
            save(row)
        print(row['task'],row['status'],pin,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advance',action='store_true')
    main(parser.parse_args().advance)
