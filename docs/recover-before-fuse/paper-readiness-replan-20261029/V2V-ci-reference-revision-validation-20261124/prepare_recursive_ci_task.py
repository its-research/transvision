"""Register the cold four-lane 34/43 CI study and dispatch on a verified idle RTX 5090 group."""
import argparse
import ast
import base64
import fcntl
import io
import json
from pathlib import Path
import sys
import zipfile

from prepare_control_census import (
    ClearML, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, ROOT,
    SAMPLE, SAMPLE_SCRIPT, REGISTERED_SAMPLE_SCRIPTS, save_once, WORKER as TRANSPORT,
)
from recursive_ci_trajectory import INVENTORY, MANIFEST

PARENT = 'a13901d7508e4f9ba3511070d90afa0c'
LOADER = '65ca3f2c212748feb036b2bccb3ecf26'
LOADER_SHA = '79a7305613a533f70b858dade0264be2fc91b68a2de19cbf8d2b061e44f72ba8'
PARENT_SHA = 'a1c3af5a18a1bd965f79f6f0148e20d7dd405c7d0106b419b40591395e56cd99'
BASE_SHA = '991fc8dbd4578c21d0f4f2e7ceaef51d20a87777b9c76389c7c958c9dcbc9dab'
STUDY_SHA = '0b9f4df58f3d8436f0f3b0e203105e00ed8886d1f3602dc0e108922c2c6b15fd'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/model_infer@sha256:a20819aa9cd3bc6bafac6be267010b60feb4e50a6f34810f48cec748be9a1aba'
GROUPS = {
    '10.100.34.130-5090:gpu0,1,2,3': ['50f902da-8571-f0df-2285-ff44d6338a48','6cd7fde3-f7ae-028b-4698-256c00f14121',
                                     '73610fa7-ec8a-28ec-3972-9b7a306c43ef','78c7a968-0751-00c9-ffa8-9a7be347306d'],
    '10.100.34.130-5090:gpu4,5,6,7': ['01f8fd8f-596a-f565-50d6-6aa8ac344153','5a40cfa6-2067-4ff9-a79a-ef5664ba80f6',
                                     '70f01ad9-8d06-c427-2d90-c68e6d82c0e0','e34cab2c-2030-08db-43b6-743630203048'],
}
RECORD = ROOT / 'recursive-ci-four-lane-task.json'
A100_PLACEMENT = ROOT / 'recursive-ci-qualified-a100-placement.json'
RTX_CHECK = "'RTX 5090' in torch.cuda.get_device_name(i) and torch.cuda.get_device_capability(i) == (12, 0)"
A100_CHECK = "'A100' in torch.cuda.get_device_name(i) and torch.cuda.get_device_capability(i) == (8, 0)"


def extend_placement(source, groups, study_pin):
    old_sets = 'WORKER_SETS = ' + repr(GROUPS)
    old_pin = 'STUDY_PIN = ' + repr(STUDY_SHA)
    loop = '    for old, new in substitutions:'
    device_check = f"(({A100_CHECK}) if worker.startswith('10.100.34.18-A100:') else ({RTX_CHECK}))"
    extension = '    substitutions.append((' + repr(RTX_CHECK) + ', ' + repr(device_check) + '))\n'
    for old, new in ((old_sets, 'WORKER_SETS = '+repr(groups)), (old_pin, 'STUDY_PIN = '+repr(study_pin)),
                     (loop, extension+loop)):
        assert source.count(old) == 1
        source = source.replace(old, new)
    compile(source, 'qualified-four-lane-ci.py', 'exec')
    return source


def program():
    names = ('recursive_ci_trajectory.py','compare_recursive_ci_trajectories.py','positive_candidate.py',
             'ci-control.py','runtime_readonly.py','validation-plan.json')
    b = io.BytesIO()
    refs = {}
    plan_pin = json.loads((ROOT/'package-manifest.json').read_bytes())
    assert plan_pin['script_sha256'] == SAMPLE_SCRIPT
    with zipfile.ZipFile(b,'w') as zipf:
        for name in sorted(names):
            data = (ROOT/name).read_bytes()
            if name.endswith('.py'):
                compile(data, name, 'exec')
            refs[name] = dict(bytes=len(data), sha256=digest(data))
            if name in plan_pin['files']:
                assert plan_pin['files'][name] == refs[name]
            info = zipfile.ZipInfo(name, (2026,11,24,0,0,0))
            info.create_system = 3
            info.external_attr = 0o600 << 16
            zipf.writestr(info,data)
    payload = b.getvalue()
    cons = dict(PACKAGE=base64.b64encode(payload).decode(), PACKAGE_SHA=digest(payload), FILES=refs,
                LOADER_TASK=LOADER, LOADER_PIN=LOADER_SHA, WORKER_SETS=GROUPS, EFFECTIVE_PIN=BASE_SHA, STUDY_PIN=STUDY_SHA,
                INVENTORY_SHA=INVENTORY, FROZEN_RUNTIME=MANIFEST, SAMPLE_TASK=SAMPLE,
                PLAN_SHA=refs['validation-plan.json']['sha256'], WITNESS_SHA=plan_pin['files']['witness.tar.gz']['sha256'])
    helpers = [ast.get_source_segment(TRANSPORT,n) for n in ast.parse(TRANSPORT).body
               if isinstance(n,ast.FunctionDef) and n.name in ('checked_download','verify_predecessor')]
    assert len(helpers) == 2
    src = '\n'.join(k+' = '+repr(v) for k,v in cons.items()) + '\n\n' + '\n\n'.join(helpers) + '\n\n' + (ROOT/'recursive_ci_worker.py').read_text()
    compile(src, 'four-lane-isolated-ci.py','exec')
    return src, cons['PACKAGE_SHA']


def small(client, task, key, want=None):
    art = metadata_for(task, key)
    ref = dict(task=task['id'], key=key, bytes=art['content_size'], sha256=art['hash'])
    if want is not None:
        assert ref == want
    b = client.read_artifact(art)
    assert len(b) == ref['bytes'] and digest(b) == ref['sha256']
    return b, ref


def verify_parents(client):
    parent = client.get_task(PARENT)
    loader = client.get_task(LOADER)
    assert parent['status'] == 'completed' and parent['project'] == loader['project']
    assert parent['container']['image'] == loader['container']['image'] == IMAGE
    assert digest(parent['script']['diff'].encode()) == PARENT_SHA and digest(loader['script']['diff'].encode()) == LOADER_SHA
    for task in (parent, loader):
        row = json.loads(small(client,task,'runtime-admission-result')[0])
        assert row['CUDA_runtime_admitted'] is True and set(row['physical_gpu_uuids']) == set(GROUPS[task['last_worker']])
        assert [v['device'] for v in row['reports']] == list(range(4))
        for checked in row['reports']:
            raw, ref = small(client, task, f"original-row-device-{checked['device']}")
            device = json.loads(raw)
            assert checked['sha256'] == ref['sha256'] and device['selected_original_rows_passed'] is True
            assert checked['rows'] == sum(len(seed['rows']) for seed in device['seeds']) == 93
    manifest = json.loads((ROOT/'historical-66-production-ci-routes.json').read_bytes())['production_entry_points'][LOADER]
    assert manifest['registered_script_sha256'] == LOADER_SHA and manifest['effective_script_sha256'] == BASE_SHA
    return parent


def sample_evidence(client, task):
    assert task['status'] == 'completed' and digest(task['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    raw, ref = small(client,task,'ci-reference-revision-samples')
    r = json.loads(raw)
    files = json.loads((ROOT/'package-manifest.json').read_bytes())['files']
    assert r['plan_sha256'] == files['validation-plan.json']['sha256'] and r['witness_sha256'] == files['witness.tar.gz']['sha256']
    assert r['scope'] == 'isolated event 000047 witnesses' and set(r['reports']) == {'34','43'}
    assert all(row['all_nine_means_and_full_covariance_match_QR'] is True for row in r['reports'].values())
    return ref['sha256']


def collect(client, task, pkg, sample_sha, groups=GROUPS, study_sha=STUDY_SHA):
    keys = {x['key'] for x in task['execution'].get('artifacts',[])}
    bk = 'ci-revision-cold-lane-bindings'
    if bk not in keys:
        assert task['status'] != 'completed'
        return
    raw, binding = small(client,task,bk)
    base = json.loads(raw)
    lanes = dict(base['lanes'])
    assert base['package_sha256'] == pkg and base['sample_task'] == SAMPLE and base['sample_sha256'] == sample_sha
    assert base['executed_base_sha256'] == study_sha and base['runtime_manifest_sha256'] == MANIFEST
    assert base['worker'] == task['last_worker']
    assert {v.removeprefix('GPU-') for v in lanes.values()} == set(groups[base['worker']])
    assert set(lanes) == {'34-candidate','43-candidate','34-independent','43-independent'}
    verified = set()
    for n in (34,43):
        key = f'ci-revision-unit{n}-paired-cold-replays'
        if key not in keys:
            continue
        data, ref = small(client,task,key)
        doc = json.loads(data)
        assert doc['source_binding'] == binding and doc['sample_sha256'] == sample_sha and doc['full_unit_acceptance'] is False
        comp = doc['numerical_comparison']
        assert comp['unit'] == n and comp['events'] == 221 and comp['corrected_ci_calls'] > 0 and comp['first_trigger']['ordinal'] <= 47
        assert comp['full_unit_acceptance'] is False and comp['all81_consistency_proven'] is False
        for mode in ('candidate','independent'):
            label=f'{n}-{mode}'
            lane=doc['lanes'][label]
            assert (lane['unit'],lane['mode'],lane['exit_code'],lane['gpu_uuid']) == (n,mode,0,lanes[label])
            ar=metadata_for(task, f'ci-revision-unit{n}-{mode}-cold-replay-archive')
            assert lane['archive'] == dict(task=task['id'],key=ar['key'],bytes=ar['content_size'],sha256=ar['hash'])
            tdata,_ = small(client,task,f'ci-revision-unit{n}-{mode}-trajectory',lane['trace'])
            tr=json.loads(tdata)
            assert tr['unit']==n and tr['committed_events']==221 and tr['trigger_calls']==comp['corrected_ci_calls']
            assert tr['full_replay_finished'] is True and tr['ci_calls']==comp['ci_calls']
        save_once(ROOT / (key+'.json'), data)
        verified.add(str(n))
        print('verified isolated paired trajectories',n,ref['sha256'])
    final = 'ci-revision-four-lane-outcome'
    if final in keys:
        docdata,_ = small(client,task,final)
        outcome=json.loads(docdata)
        assert set(outcome['pairs']) == verified and outcome['full_unit_acceptance'] is False
        save_once(ROOT/(final+'.json'),docdata)
        if task['status'] == 'completed':
            assert verified == {'34','43'} and not outcome['errors']
    elif task['status'] == 'completed':
        raise ValueError('Missing final four-lane outcome')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--register',action='store_true')
    mode.add_argument('--advance',action='store_true')
    args=parser.parse_args()
    source, package_sha = program()
    pin = digest(source.encode())
    print('worker', pin, 'package', package_sha)
    if not (args.register or args.advance):
        return
    client=ClearML()
    if args.register:
        parent=verify_parents(client)
        name='V2V CI revision cold paired units34 43 four independent lanes '+pin[:12]
        task=register_derived_task(client,parent,name,'isolated-ci-34-43-four-lane.py',source)
        assert task['container']['image']==IMAGE and task['project']==client.get_task(SAMPLE)['project']
        rec=dict(task=task['id'],parent=PARENT,sample=SAMPLE,source_sha256=pin,package_sha256=package_sha,container_image=IMAGE,
                 planned_events_per_lane=221,lanes=['34-candidate','43-candidate','34-independent','43-independent'],formal_acceptance=False)
        save_once(RECORD, encoded(rec))
        print('registered', task['id'], task['status'])
        return
    record=json.loads(RECORD.read_bytes())
    assert record['source_sha256']==pin and record['package_sha256']==package_sha and record['parent']==PARENT
    task=client.get_task(record['task'])
    groups, study_pin = GROUPS, STUDY_SHA
    pools = {'GPU4-5090':'10.100.34.130-5090'}
    if A100_PLACEMENT.exists():
        placement = json.loads(A100_PLACEMENT.read_bytes())
        qualification = json.loads((ROOT/'a100-four-card-cuda-readback.json').read_bytes())
        assert placement['qualification'] == qualification['aggregate'] and placement['task'] == task['id']
        groups = dict(GROUPS)
        groups[qualification['worker']] = qualification['uuids']
        study_pin = placement['study_sha256']
        source = extend_placement(source, groups, study_pin)
        assert digest(source.encode()) == placement['source_sha256']
        if task['script']['diff'] != source:
            assert task['status'] == 'created' and digest(task['script']['diff'].encode()) == pin
            client._api('tasks.edit', {'task':task['id'], 'script':dict(task['script'],diff=source)})
            task = client._api('tasks.get_by_id', {'task':task['id']})['task']
        # A generic queue may offer either half. Admit it when every idle listener is qualified.
        workers = client._api('workers.get_all', {})['workers']
        idle = {w['id'] for w in workers if w['id'].startswith('10.100.34.18-A100:gpu')
                and w['id'].split(':gpu')[-1] in ('0,1,2,3','4,5,6,7') and not w.get('task')}
        if idle and idle <= groups.keys():
            pools['GPU4-A100'] = '10.100.34.18-A100'
    assert task['script']['diff']==source and task['container']['image']==IMAGE and task['parent']==PARENT
    sample=client.get_task(SAMPLE)
    assert sample['project']==task['project'] and digest(sample['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    if sample['status']!='completed':
        assert task['status']=='created'
        print('sample ended without a verified result' if sample['status'] in ('failed','closed','stopped') else 'waiting for full covariance sample',sample['status'])
        return
    sample_sha=sample_evidence(client,sample)
    if task['status']!='created':
        collect(client,task,package_sha,sample_sha,groups,study_pin)
        print('task',task['id'],task['status'])
        return
    # The production image and both disjoint physical 5090 groups were admitted from registered evidence.
    # Preserve existing queue priority and avoid overlapping an eight-card allocation.
    qid=enqueue_on_idle_four(client,task['id'],pool_hosts=pools)
    if qid is None:
        print('waiting for an admitted idle four-card worker', list(pools))
        return
    print('dispatched four cold lanes',task['id'],qid)


if __name__=='__main__':
    if not __debug__:
        sys.exit('Verification assertions are required')
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

