"""Register, release and collect the original/staged unit 53 database comparison."""
import argparse
import ast
import fcntl
import json
from pathlib import Path

from prepare_control_census import (
    ClearML, ELIGIBLE_POOLS, ROOT, WORKER, digest, encoded, enqueue_on_idle_four,
    metadata_for, register_derived_task, save_once,
)

TRACE = 'b7beb87b668b0bc8fee7eb84ad4fe6d69f8cbfb6debd68b47f418b232a57b36c'
PARENT = 'f634e9aaa0944f8ea53e15484446bc7b'
PARENT_SHA = 'a25e414505b140474ca705b6c1dee20efeb4dc0d1696c92be9d6cdc7e5108b83'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
PREPARATION_SHA = '07fd65632777500cf4dbc067b224fb2d3dbaeea1016efba5b724fec745054d52'
HISTORY_SHA = '20f4fdc955a944c5c9be4af55edcc7834ebaf8b9fa43b3b649ceb0a211affc72'
POOLS = {'GPU4-A100': '10.100.34.18-A100', **ELIGIBLE_POOLS}
WORKERS = tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3', 'gpu4,5,6,7'))
RECORD = ROOT / 'unit53-archive-member-task.json'
RESULT = 'unit53-original-and-staged-database'


def source():
    trace = (ROOT / 'current-ten-ci-prefix-readback.json').read_bytes()
    assert digest(trace) == TRACE
    row, = [r for r in json.loads(trace)['units'] if r['unit'] == 53]
    mid = row['bridge']
    assert mid['first'] == mid['last'] == 68 and mid['upstream_archive_member_readback_pending']
    inputs = dict(source_trace_sha256=TRACE, checkpoint_task=mid['task'], event=mid['event'],
                  expected_database=mid['original_database'], preceding_history_sha256=HISTORY_SHA,
                  original=dict(artifact=row['cold']['failed_partial_archive'],
                                member='complete-unit-0053/replay/sequence-0.sqlite'),
                  staged=dict(artifact=mid['staged_input'], member='source53.sqlite',
                              preparation_member='candidate53/preparation-receipt.json', preparation_sha256=PREPARATION_SHA))
    checked, = [n for n in ast.parse(WORKER).body if isinstance(n, ast.FunctionDef) and n.name == 'checked_download']
    program = ('from urllib.parse import urlsplit\nimport requests\nfrom clearml.backend_api.session import Session\n'
               + 'INPUTS = ' + repr(inputs) + '\nWORKERS = ' + repr(WORKERS) + '\n'
               + ast.get_source_segment(WORKER, checked) + '\n\n'
               + (ROOT / 'unit53_archive_member_worker.py').read_text())
    compile(program, 'unit53-archive-member.py', 'exec')
    return program, inputs, mid['slot_receipt']


def check_registered_inputs(c, inputs, slot_pin):
    pins = [inputs['original']['artifact'], inputs['staged']['artifact'], slot_pin]
    ids = [p['task'] for p in pins]
    summaries = c._api('tasks.get_all', {'id': ids, 'only_fields': ['id','project','execution.artifacts']})['tasks']
    tasks = {t['id']: t for t in summaries}
    assert set(tasks) == set(ids) and len({t['project'] for t in summaries}) == 1
    for ref in pins:
        entry = metadata_for(tasks[ref['task']], ref['key'])
        assert (entry['content_size'], entry['hash']) == (ref['bytes'], ref['sha256'])
    raw = c.read_artifact(metadata_for(tasks[slot_pin['task']], slot_pin['key']))
    assert digest(raw) == slot_pin['sha256'] and len(raw) == slot_pin['bytes']
    slot = json.loads(raw)
    staged = inputs['staged']['artifact']
    assert slot['unit']==53 and slot['exit_code']==0 and slot['slot_passed'] is True
    assert slot['input_sha256'] == staged['sha256'] and slot['source_task'] == staged['task']
    return tasks[slot_pin['task']]['project']


def validate_result(report, inputs, tid, worker):
    assert report['task'] == tid and report['worker'] == worker and worker in WORKERS
    assert report['unit'] == 53 and report['source_trace_sha256'] == TRACE
    assert report['checkpoint_task'] == inputs['checkpoint_task'] and report['event'] == inputs['event']
    expected = inputs['expected_database']
    assert report['expected_database'] == expected and report['formal_acceptance'] is False
    for kind in ('original', 'staged'):
        got = report[kind]
        assert got['artifact'] == inputs[kind]['artifact'] and got['member'] == inputs[kind]['member']
        assert got['observed_database'] == expected
    assert report['database_bytes_match'] is True
    assert report['staged']['preparation_sha256'] == inputs['staged']['preparation_sha256']


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--register', action='store_true')
    mode.add_argument('--advance', action='store_true')
    args = cli.parse_args()
    script, inputs, slot = source()
    sha = digest(script.encode())
    if not (args.register or args.advance):
        print('Unit 53 archive member worker', sha)
        return
    client = ClearML()
    name = 'V2V unit 53 original and staged database member readback ' + sha[:12]
    if args.register:
        project = check_registered_inputs(client, inputs, slot)
        parent = client.get_task(PARENT)
        assert parent['project'] == project and digest(parent['script']['diff'].encode()) == PARENT_SHA
        assert parent['container']['image'] == IMAGE
        task = register_derived_task(client, parent, name, 'unit53-archive-member.py', script)
        assert task['container']['image'] == IMAGE and task['script']['requirements'] == parent['script']['requirements']
        save_once(RECORD, encoded(dict(task=task['id'], parent=PARENT, source_sha256=sha, source_trace_sha256=TRACE,
                                       name=name, image=IMAGE, project=project, pools=POOLS, formal_acceptance=False)))
        print('registered', task['id'], task['status'])
        return
    record = json.loads(RECORD.read_bytes())
    assert record['source_sha256'] == sha and record['source_trace_sha256'] == TRACE and record['pools'] == POOLS
    tid = record['task']
    fields = ['id','parent','project','name','status','script.diff','container.image','last_worker','execution.artifacts']
    task, = client._api('tasks.get_all', {'id': [tid], 'only_fields': fields})['tasks']
    assert task['id'] == tid and task['parent'] == record['parent'] == PARENT
    assert task['project'] == record['project'] and task['container']['image'] == IMAGE
    assert task['name'] == name and task['script']['diff'] == script
    if task['status'] == 'created':
        check_registered_inputs(client, inputs, slot)
        qid = enqueue_on_idle_four(client, tid, pool_hosts=POOLS)
        print('dispatched '+qid if qid else 'awaiting an idle four-card worker', tid)
    elif task['status'] == 'completed':
        artifact = metadata_for(task, RESULT)
        raw = client.read_artifact(artifact)
        assert len(raw) == artifact['content_size'] and digest(raw) == artifact['hash']
        validate_result(json.loads(raw), inputs, tid, task['last_worker'])
        save_once(ROOT / (RESULT+'.json'), raw)
        print('verified registered archive and staged database', tid, artifact['hash'])
    else:
        print(tid, task['status'], task.get('last_worker'))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Receipt checks must be enabled')
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()

