"""Submit official M1 metrics using the already published native evaluator runtime."""
import argparse
import json
import inspect
from pathlib import Path
import re

from audit_native_identity_baselines import CONFIGS
from prepare_native_rbf_ablation_inputs import NATIVE_METHODS as ABLATIONS
from collect_native_clearml import CoverageReader, OUT, metadata_for
from prepare_control_census import register_derived_task
from read_native_metric_receipt import digest
from v2v_worker_batch import require_batch
from verify_native_staging import expected, GT, PRED

IDENTITY_METHODS = (*CONFIGS,*ABLATIONS)

ROOT = Path(__file__).resolve().parent
STEP_PAYLOAD = r"\(True,\s*(\d+),\s*\[(?:'[0-9.]+')?\]\)"
STEP_LINE = re.compile(rf"^COHORT_STEP\s+(\d)\s+{STEP_PAYLOAD}\s*$", re.MULTILINE)

THRESHOLD_COUNTER = '''
_load_native_for_progress = load_native

def load_native(source):
    native = _load_native_for_progress(source)
    get_thresholds = native.trackingEvaluation.getThresholds

    def report_threshold_count(evaluation, *args, **kwargs):
        result = get_thresholds(evaluation, *args, **kwargs)
        print('NATIVE_THRESHOLD_TOTAL', len(result[0]), flush=True)
        return result

    native.trackingEvaluation.getThresholds = report_threshold_count
    return native

'''


def native_metric_threshold_steps(events, groups):
    """Read complete steps, including older messages with unambiguous interleaving."""
    allowed = {str(group) for group in groups}
    latest = {}
    for event in events:
        message = event['msg']
        pairs = STEP_LINE.findall(message)
        fragment = STEP_LINE.sub('', message)
        payloads = re.findall(STEP_PAYLOAD, fragment)
        count = fragment.count('COHORT_STEP')
        # Threads can write the same threshold count into a shared message.
        # Recover such a message only when every group and count is unambiguous.
        if len(payloads) == count >= 2 and len(set(payloads)) == 1:
            group_text = re.sub(STEP_PAYLOAD, '', fragment).replace('COHORT_STEP', '')
            merged_groups = ''.join(group_text.split())
            if len(merged_groups) == count and len(set(merged_groups)) == count and set(merged_groups) <= allowed:
                pairs.extend((group, payloads[0]) for group in merged_groups)
        for group, step in pairs:
            if group in allowed:
                latest[int(group)] = max(latest.get(int(group), (0, 0)), (int(step), event['timestamp']))
    return latest


OVERLAY = '''
    overlay = Task.get_task(task_id=METRIC_INPUT_TASK).artifacts['m1-native-inputs']
    uri = urlsplit(overlay.url)
    assert uri.scheme == 'http' and uri.netloc in {'10.100.35.118:8081', '10.100.34.118:8081'}
    overlay_path = Path(StorageManager.get_local_copy(
        remote_url=uri._replace(netloc='10.100.34.118:8081').geturl(), extract_archive=False))
    assert digest(overlay_path) == METRIC_INPUT_SHA
    inputs = root / 'm1'
    inputs.mkdir()
    with tarfile.open(overlay_path) as tar:
        tar.extractall(inputs, filter='data')
'''


DIRECT = """
    inputs = root / 'm1'
    inputs.mkdir()
    bound = {}
    for group, record in CONVERTED.items():
        asset = Task.get_task(task_id=record['task']).artifacts[record['key']]
        uri = urlsplit(asset.url)
        assert uri.scheme == 'http' and uri.netloc in {'10.100.35.118:8081', '10.100.34.118:8081'}
        local = Path(StorageManager.get_local_copy(
            remote_url=uri._replace(netloc='10.100.34.118:8081').geturl(), extract_archive=False))
        assert local.stat().st_size == record['size'] and digest(local) == record['sha256']
        base = inputs / f'cohort{group}'
        base.mkdir()
        with tarfile.open(local) as tar:
            tar.extractall(base, filter='data')
        conversion = json.loads((base/'independent-conversion.json').read_bytes())
        replay = json.loads((base/'independent-replay.json').read_bytes())
        assert replay['cohort'] == conversion['group'] == group
        assert replay['events'] == conversion['frames'] == 1993
        assert replay['sequences'] == conversion['sequences'] == 9
        assert replay['artifact_sha256'] == conversion['replay_archive_sha256'] == record['replay_sha256']
        converted = base / 'converted'
        assert digest(converted/'manifest.json') == conversion['converted_manifest_sha256']
        assert digest(converted/'predictions.jsonl') == conversion['predictions_sha256']
        assert digest(converted/'ground_truth.jsonl') == conversion['ground_truth_sha256'] == GT_SHA
        pred, count = expected(converted, 'predictions')
        truth, labels = expected(converted, 'ground_truth')
        assert count == conversion['objects'] and labels == 31419
        bound[str(group)] = dict(manifest=conversion['converted_manifest_sha256'], native={**pred, **truth})
        print('M1_METRICS_INPUT_READY', group, count, flush=True)
    (inputs/'inputs.json').write_text(json.dumps(bound))
"""


def worker_source(parent_code, owner, sha, groups, converted=None, method="M1", *, four_way=False):
    cases = [(group * 9, group * 9 + 8) for group in groups]
    program, count = re.subn(r'^CASES=.*$', f'CASES={cases!r}\nPARALLEL_UNITS={cases!r}',
                             parent_code, flags=re.MULTILINE)
    assert count == 1
    program, count = re.subn(r'^def main\(\):$', 'def main():\n    assert CASES == PARALLEL_UNITS',
                             program, flags=re.MULTILINE)
    assert count == 1
    assert program.count('    def run_case(case):') == 1
    program = program.replace('    def run_case(case):', """    from threading import Lock

    log_lock = Lock()

    def native_log(*values):
        with log_lock:
            print(*values, flush=True)

    def run_case(case):""")
    for event in ('NATIVE_PROCESS_STARTED', 'COHORT_STEP', 'COHORT_REPORT'):
        pattern = rf"print\(({event!r},[^\n]*),\s*flush=True\)"
        program, count = re.subn(pattern, r'native_log(\1)', program)
        assert count == 1, event
    transport = DIRECT if converted is not None else OVERLAY
    program = program.replace("    spec=json.loads((root/'inputs.json').read_bytes())",
                              transport + "    spec=json.loads((inputs/'inputs.json').read_bytes())")
    program = program.replace("        base=root/f'cohort{g}'", "        base=inputs/f'cohort{g}'")
    program = program.replace("task_name='V2V native recovery'", f"task_name='V2V {method} official native metrics'")
    program = program.replace('def digest(path):', f'METRIC_INPUT_TASK={owner!r}\nMETRIC_INPUT_SHA={sha!r}\n\ndef digest(path):')
    if converted is not None:
        gt_sha = '101f41ef28773aa88046288140a035aacd423bb55eb0eb5c146824ab37857833'
        declarations = (f'CONVERTED={converted!r}\nGT_SHA={gt_sha!r}\n'
                        f'PRED=Path({str(PRED)!r})\nGT=Path({str(GT)!r})\n')
        program = program.replace('def main():', declarations + inspect.getsource(expected) + '\n\ndef main():')
    if four_way:
        canary = "    print('FIXED_NATIVE_CANARY_PASSED',flush=True)\n"
        assert program.count(canary) == 1
        hook = f'    threshold_counter = {THRESHOLD_COUNTER!r}\n'
        hook += '''    native_path = root/'native.py'
    original = native_path.read_text()
    entry = re.search(r"(?m)^if __name__ == .*__main__.*:$", original)
    assert entry is not None
    modified = original[:entry.start()] + threshold_counter + original[entry.start():]
    compile(modified, str(native_path), 'exec')
    native_path.write_text(modified)
'''
        program = program.replace(canary, canary + hook)
        state = '            step=None\n'
        assert program.count(state) == 1
        program = program.replace(state, state + '            total = None\n')
        observation = "                text=status.read_text() if status.exists() else ''\n"
        assert program.count(observation) == 1
        program = program.replace(observation, observation + '''                if total is None:
                    planned = re.search(r"(?m)^NATIVE_THRESHOLD_TOTAL (\\d+)$", text)
                    if planned is not None:
                        total = int(planned.group(1))
                        native_log('COHORT_THRESHOLD_TOTAL', g, total)
''')
        old = '    with ThreadPoolExecutor(3) as pool:'
        assert program.count(old) == 1
        program = program.replace(old, '''    parallel = min(4, len(CASES), len(os.sched_getaffinity(0)))
    if parallel < 2:
        raise RuntimeError('native evaluation requires two available CPU slots')
    native_log('NATIVE_METRIC_PARALLEL_LIMIT', parallel)
    with ThreadPoolExecutor(parallel) as pool:''')
    assert "base=inputs/" in program and "spec=json.loads((inputs/" in program
    compile(program, 'm1_official_metrics.py', 'exec')
    return program


def direct_source(client, parent, groups, method='M1', *, four_way=False):
    prefix = method.lower()
    index = ROOT / f'{prefix}-conversion-dispatch.json'
    if not index.exists():
        return None
    replay_pins = {}
    for record in json.loads((ROOT/f'{prefix}-nine-dispatch.json').read_bytes()):
        task = client._api('tasks.get_by_id', {'task': record['task']})['task']
        keys = {a['key'] for a in task.get('execution', {}).get('artifacts', [])}
        for group in set(record['groups']) & set(groups):
            if f'{prefix}-{group}' in keys:
                replay_pins[group] = metadata_for(task, f'{prefix}-{group}')['hash']
    converted = {}
    for record in json.loads(index.read_bytes()):
        task = client._api('tasks.get_by_id', {'task': record['task']})['task']
        keys = {a['key'] for a in task.get('execution', {}).get('artifacts', [])}
        for group in set(record['groups']) & set(replay_pins):
            key = f'{prefix}-converted-{group}'
            if key in keys:
                a = metadata_for(task, key)
                converted[group] = dict(task=record['task'], key=key, size=a['content_size'],
                                        sha256=a['hash'], replay_sha256=replay_pins[group])
    if set(converted) != set(groups):
        return None
    return worker_source(parent['script']['diff'], None, None, groups, converted, method, four_way=four_way)


def main(groups, queue_name, method='M1'):
    prefix = method.lower()
    root = OUT / prefix
    batch = '-'.join(map(str, groups))
    package = root / f'formal-inputs-{batch}.tar.gz'
    base = json.loads((OUT / 'native-clearml-compute-task.json').read_bytes())
    client = CoverageReader()
    queue, = client._api('queues.get_all', {'name': '^' + re.escape(queue_name) + '$'})['queues']
    workers = client._api('workers.get_all', {'last_seen': 180})['workers']
    idle = [w['id'] for w in workers if not w.get('task') and any(q['id'] == queue['id'] for q in w['queues'])]
    if not idle or queue.get('entries'):
        print('waiting for an idle worker', queue_name)
        return
    parent = client.get_task(base['task'])
    four_way = queue_name == 'GPU4-5090'
    if not package.is_file():
        code = direct_source(client, parent, groups, method, four_way=four_way)
        if code is None:
            print('waiting for all requested conversion artifacts')
            return
    else:
        if method != 'M1':
            raise ValueError('learned+CI metrics use independently converted ClearML artifacts')
        pin = digest(package)
        upload = root / f'm1-metric-upload-{batch}.json'
        if upload.exists():
            rec = json.loads(upload.read_bytes())
            assert rec['sha256'] == pin
            owner = rec['task']
        else:
            from clearml import Task
            from clearml.backend_api.session import Session

            asset = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
                              task_name='V2V M1 native evaluation inputs ' + batch, reuse_last_task_id=False,
                              output_uri=Session.get_files_server_host(), auto_connect_frameworks=False)
            assert asset.upload_artifact('m1-native-inputs', package, wait_on_upload=True)
            owner = asset.id
            asset.close()
            upload.write_text(json.dumps(dict(task=owner, sha256=pin)))
        artifact = metadata_for(client.get_task(owner), 'm1-native-inputs')
        assert (artifact['hash'], artifact['content_size']) == (pin, package.stat().st_size)
        code = worker_source(parent['script']['diff'], owner, pin, groups, four_way=four_way)
    task = register_derived_task(client, parent, f'V2V {method} official native metrics ' + batch,
                                 'm1_official_metrics.py', code)
    require_batch(task)
    if task['status'] == 'created':
        client._api('tasks.enqueue', {'task': task['id'], 'queue': queue['id']})
    root.mkdir(parents=True, exist_ok=True)
    (root / f'{prefix}-metric-dispatch-{batch}.json').write_text(json.dumps(dict(task=task['id'], groups=groups, queue=queue_name)))
    print(task['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='+', type=int, choices=range(9))
    parser.add_argument('--queue', default='GPU4-5090')
    parser.add_argument('--method', choices=('M0', 'M1', 'M2', 'M3', 'M4', 'learned-ci', 'geometry', *IDENTITY_METHODS), default='M1')
    args = parser.parse_args()
    groups = sorted(set(args.groups))
    if len(groups) < 2:
        parser.error('at least two distinct cohorts are required')
    main(groups, args.queue, args.method)
