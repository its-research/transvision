"""Bind a full-cohort IoU reuse qualification to existing official M4 results."""

import argparse
from datetime import datetime
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import re
from struct import pack
from tempfile import NamedTemporaryFile

from collect_native_clearml import CoverageReader, OUT, metadata_for
from dispatch_native_learned_ci import idle_queue
from dispatch_native_m1_readback import worker_inputs
from native_operating_counts import SUMMARY
from prepare_control_census import register_derived_task
from qualify_native_iou_reuse import reuse_iou
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch

ROOT = Path(__file__).resolve().parent
PARENT = '67c13a9147224aec9419b64d694beb71'
GROUPS = [2, 3]
REGISTRY = ROOT/'native-iou-reuse-full-qualification.json'

HOOK = """
import atexit
from collections import Counter
import numpy as np

{reuse_source}
_original_load_native = load_native

def load_native(source):
    native = _original_load_native(source)
    counts = reuse_iou(native)

    def report_counts():
        if counts:
            (Path.cwd().parent/'iou-reuse-counts.json').write_text(json.dumps(dict(counts)))

    atexit.register(report_counts)
    return native

"""
INSTALL = """
    native_path = root/'native.py'
    original_wrapper = native_path.read_text()
    hook = NATIVE_IOU_HOOK
    start = re.search(r"(?m)^if __name__ == .*__main__.*:$", original_wrapper)
    assert start
    candidate_wrapper = original_wrapper[:start.start()] + hook + original_wrapper[start.start():]
    compile(candidate_wrapper, str(native_path), 'exec')
    native_path.write_text(candidate_wrapper)
"""
COMPARE = """
        from struct import pack

        expected = REFERENCE[g]
        summary_hash = digest(base/'formal'/NATIVE_SUMMARY)
        assert summary_hash == expected['summary_sha256']
        assert set(report['metrics']) == set(expected['metrics'])
        assert all(pack('>d', x) == pack('>d', expected['metrics'][k])
                   for k, x in report['metrics'].items())
        overlap = json.loads((base/'formal/iou-reuse-counts.json').read_bytes())
        assert overlap['hits'] > 0 and overlap['original_calls'] > 0
        proof = dict(group=g, task=task.id, metrics=report['metrics'],
                     summary_sha256=summary_hash, formal_reference=expected, overlap=overlap,
                     runtime_package_sha256=PACKAGE_SHA, wrapper_sha256=digest(root/'native.py'),
                     converted_manifest_sha256=spec[str(g)]['manifest'])
        output = root/f'iou-reuse-qualification-{g}.json'
        output.write_text(json.dumps(proof, indent=2)+'\\n')
        assert task.upload_artifact(f'iou-reuse-qualification-{g}',output,wait_on_upload=True)
        native_log('IOU_REUSE_QUALIFICATION_COMPLETE',g,overlap)
"""


def once(code, old, new):
    assert code.count(old) == 1, old[:100]
    return code.replace(old, new)


def prepare_worker(parent, reference):
    code = parent['script']['diff']
    grouped = [(g*9,g*9+8) for g in GROUPS]
    for name in ('CASES', 'PARALLEL_UNITS', 'CONVERTED'):
        lines = re.findall(rf'^{name}=.*$',code,re.M)
        assert len(lines)==1
        items = worker_inputs(parent,name)
        value = grouped if name != 'CONVERTED' else {g:items[g] for g in GROUPS}
        code = once(code, lines[0], f'{name}={value!r}')
    hook = HOOK.format(reuse_source=inspect.getsource(reuse_iou))
    compile(hook, 'native-iou-hook.py', 'exec')
    metadata = (f'REFERENCE={reference!r}\nNATIVE_SUMMARY={SUMMARY!r}\nNATIVE_IOU_HOOK={hook!r}\n')
    code = once(code, 'def main():', metadata+'\n\ndef main():')
    code = once(code, "task_name='V2V M4 official native metrics'", "task_name='V2V M4 IoU reuse qualification'")
    fence = "    print('FIXED_NATIVE_CANARY_PASSED',flush=True)\n"
    code = once(code, fence, fence+INSTALL)
    code = once(code, '    with ThreadPoolExecutor(3) as pool:', '    with ThreadPoolExecutor(2) as pool:')
    start = code.index('        receipt=dict(group=g,task=task.id')
    end = code.index('    with ThreadPoolExecutor(2)',start)
    code = code[:start] + COMPARE + code[end:]
    compile(code,'native-iou-qualification-worker.py','exec')
    return code


def reference_receipts(client, parent):
    pinned = {}
    for group in GROUPS:
        folder = OUT/'m4'/f'cohort{group}'
        metric = folder/'independent-metrics.json'
        counts = json.loads((folder/'independent-operating-counts.json').read_bytes())
        data = json.loads(metric.read_bytes())
        registered = metadata_for(parent,f'cohort{group}-native-files')
        small = metadata_for(parent,f'cohort{group}-native-receipt')
        raw = client.read_artifact(small)
        assert len(raw)==small['content_size'] and hashlib.sha256(raw).hexdigest()==small['hash']
        remote = json.loads(raw)
        assert counts['formal_receipt_sha256']==digest(metric)
        assert data['group']==remote['group']==counts['group']==group
        assert data['task']==remote['task']==PARENT and data['archive_sha256']==registered['hash']
        assert data['conversion_sha256']==digest(folder/'independent-conversion.json')
        assert remote['converted_manifest_sha256']==digest(folder/'converted/manifest.json')
        assert small['hash']==data['receipt_sha256'] and remote['metrics']==data['metrics']
        assert data['frames']==1993 and data['sequences']==9 and data['verified_thresholds']==len(counts['sweep'])
        pinned[group] = dict(task=PARENT, formal_receipt_sha256=digest(metric),
            formal_archive_sha256=registered['hash'], summary_sha256=counts['source_sha256'],
            metrics=data['metrics'], frames=data['frames'], sequences=data['sequences'],
            threshold_rows=data['verified_thresholds'])
    return pinned


def save_registry(row):
    with NamedTemporaryFile(mode='w',dir=REGISTRY.parent,delete=False) as output:
        json.dump(row,output,indent=2)
        output.write('\n')
    Path(output.name).replace(REGISTRY)


def qualify_receipts(client, task, row):
    receipts = {}
    for group in GROUPS:
        key = f'iou-reuse-qualification-{group}'
        asset = metadata_for(task,key)
        raw = client.read_artifact(asset)
        assert len(raw)==asset['content_size'] and hashlib.sha256(raw).hexdigest()==asset['hash']
        proof = json.loads(raw)
        prior = row['references'][str(group)]
        assert (proof['group'],proof['task'])==(group,task['id'])
        assert proof['formal_reference']==prior
        assert proof['summary_sha256']==prior['summary_sha256']
        assert proof['runtime_package_sha256']==row['asset_sha256']
        assert proof['converted_manifest_sha256']==digest(OUT/'m4'/f'cohort{group}'/'converted/manifest.json')
        assert proof['metrics'].keys()==prior['metrics'].keys()=={'AMOTA','AMOTP','sAMOTA'}
        assert all(pack('>d',value)==pack('>d',prior['metrics'][name]) for name,value in proof['metrics'].items())
        overlap = proof['overlap']
        assert all(type(overlap[k]) is int and overlap[k]>0 for k in ('hits','original_calls','matrix_bytes'))
        assert overlap['matrix_bytes']==9*overlap['original_calls']
        receipts[str(group)] = dict(artifact=key,sha256=asset['hash'],receipt=proof)
    assert len({rec['receipt']['wrapper_sha256'] for rec in receipts.values()})==1
    return receipts


def advance_qualification(client, queue=None):
    if not REGISTRY.exists():
        return None
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        row = json.loads(REGISTRY.read_bytes())
        task = client.get_task(row['task'])
        assert row['groups']==GROUPS and task['parent']==PARENT
        assert row['program_sha256']==hashlib.sha256(task['script']['diff'].encode()).hexdigest()
        changed = dict(row,status=task['status'],worker=task.get('last_worker'))
        released = task['status']=='created' and queue is not None
        if released:
            require_batch(task)
            client._api('tasks.enqueue',{'task':task['id'],'queue':queue['id']})
            current = client.get_task(task['id'])
            changed.update(status=current['status'],worker=current.get('last_worker'),queue=queue['name'])
        if task['status']=='completed' and 'qualification' not in row:
            try:
                receipts = qualify_receipts(client,task,row)
            except (AssertionError,KeyError,TypeError,ValueError) as error:
                changed['qualification'] = dict(accepted=False, error=str(error) or type(error).__name__)
            else:
                changed['qualification'] = dict(accepted=True,receipts=receipts)
        if changed!=row:
            changed['observed_at'] = datetime.now().astimezone().isoformat()
            save_registry(changed)
        return changed if released else None


def main(enqueue):
    client = CoverageReader()
    parent = client.get_task(PARENT)
    assert parent['status']=='completed'
    package = client.get_task(worker_inputs(parent,'INPUT_TASK'))
    metadata = metadata_for(package,'verified-native-recovery-inputs')
    assert metadata['hash']==worker_inputs(parent,'PACKAGE_SHA')
    references = reference_receipts(client,parent)
    code = prepare_worker(parent,references)
    pin = hashlib.sha256(code.encode()).hexdigest()
    task = register_derived_task(client,parent,f'V2V M4 IoU reuse qualification 2 3 {pin[:12]}',
                                 'native-iou-qualification-worker.py',code)
    require_batch(task)
    with REGISTRY.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if REGISTRY.exists():
            prior = json.loads(REGISTRY.read_bytes())
            assert (prior['task'],prior['program_sha256'])==(task['id'],pin)
        else:
            save_registry(dict(observed_at=datetime.now().astimezone().isoformat(),
                task=task['id'],groups=GROUPS,status=task['status'],worker=task.get('last_worker'),
                program_sha256=pin,asset_sha256=metadata['hash'],references=references))
    advance_qualification(client,idle_queue(client) if enqueue else None)
    print(task['id'],json.loads(REGISTRY.read_bytes())['status'],pin,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enqueue',action='store_true')
    main(parser.parse_args().enqueue)
