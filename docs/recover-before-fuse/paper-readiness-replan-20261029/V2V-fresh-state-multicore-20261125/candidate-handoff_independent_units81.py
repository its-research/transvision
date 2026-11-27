import argparse
import ast
import fcntl
import hashlib
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from collect_verified_coverage import (
    BATCHES, ClearML, KINDS, derived_subset_source, digest, metadata_for,
    register_subset, subset_batches, stage_frozen_semantic_entry,
)

ROOT = Path('/Volumes/Data/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-clearml-readbacks-20261124')
CPU4_ROOT = ROOT.parent / 'V2V-fresh-state-multicore-20261125'
sys.path.insert(0, str(CPU4_ROOT))
import cpu4_registry_candidate as CPU4
PRIMARY = 'fba9d89ec29e485a9f35df12dd7639ad'
PAIR = '28732877488d49f1826393189f893987'
A = '663ee16c68c6493c8ba58ba3a5a986ac'
B = '14924d7edee047239564758315bda397'
EIGHT = 'b7d728d006454cab88685837a34bbd5f'
RECEIPTS = '67175ab3dbe149a59d77606a8b710e8e'
CORRECTED_41_PRODUCER = 'ddca99cf430f41809f79b65fcb761f11'
CORRECTED_41_ARCHIVE = {
    'bytes': 508288689,
    'sha256': '2a91e210ae275b5983f339ef90368874371be52c45ceb4ce5adfd584b86cd39a',
}

def routes(n):
    reference = '7145964e20704b308a9ec25bc0f5fdff' if n==41 else (
        'e5530e08bab049c0a5d94a33c4fab8b2' if n in (50,59,68) else '9d81e342b7dd45d29e0e75f184163db3')
    shape = '24a2b26557584da0a9a8d1b00018be29' if n==41 else 'e1a36665840a4ef58a544bdb144cb91b'
    semantics = PAIR if n==14 else '093bfff4818b4ec7b72b5944747c4685' if n==41 else EIGHT
    state = PAIR if n in (14,41) else A if n in (50,53,59,68) else B
    base = dict(raw=reference,factors=reference,structure=shape,causal=semantics,
                conditional_action_search=semantics,fresh_state=state)
    return CPU4.route(base, n)

def read_doc(client, artifact):
    body = client.read_artifact(artifact)
    assert len(body)==artifact['content_size'] and digest(body)==artifact['hash']
    return json.loads(body)

@lru_cache(maxsize=64)
def artifact_task(client, task_id):
    rows = client._api('tasks.get_all', {'id': [task_id], 'only_fields': ['id', 'execution.artifacts']})['tasks']
    task, = rows
    assert task['id'] == task_id
    return task

def ready_case(client, spec):
    n = spec['unit']
    found = {}
    for kind, task_id in routes(n).items():
        t = artifact_task(client, task_id)
        key = f'unit{n}-independent-{kind}'
        matches = [a for a in t['execution'].get('artifacts',[]) if a['key']==key]
        if not matches:
            return False
        assert len(matches)==1
        found[kind] = matches[0]
    assert set(found)==KINDS
    verify_case_sources(client, spec, found)
    return True

def verify_case_sources(client, spec, found):
    n = spec['unit']
    producer = artifact_task(client, spec['producer'])
    source = producer if n==41 else artifact_task(client, RECEIPTS)
    rec = read_doc(client, metadata_for(source,f'unit{n}-independent-archive-readback'))
    ar = metadata_for(producer,f'unit{n}-complete-resume')
    assert rec['unit']==n and rec['producer']==spec['producer']==producer['id']
    assert rec['all_event_ids_and_serialized_outputs_verified'] is True
    if n == 41:
        # This frozen join resolves its archive from the corrected production task at runtime.
        assert producer['id'] == CORRECTED_41_PRODUCER
        expected_archive = CORRECTED_41_ARCHIVE
        if 'archive' in spec:
            assert spec['archive'] == expected_archive
    else:
        expected_archive = spec['archive']
    assert rec['archive']==expected_archive==dict(bytes=ar['content_size'],sha256=ar['hash'])
    assert (rec['events'],rec['factor_rows'])==(spec['events'],spec['factor_rows'])
    for kind,a in found.items():
        doc = read_doc(client,a)
        b,r = doc.get('binding',doc),doc.get('result',doc)
        assert b['database_sha256']==rec['database']['sha256']
        if kind in ('raw','factors'):
            assert r['rows']==rec['factor_rows']
            if kind=='raw':
                assert r['complete_original_sequence'] and r['events']==rec['events']
                assert r['all_203_features_and_world_state_values_bound_to_raw_cache']
            else:
                assert r['independent_logits_and_factors_recomputed']
        else:
            assert b['kind']==kind and r['events']==rec['events']
            required={
                'structure':('strict_explicit_residual_partition_pass','all_padded_mass_arithmetic_independently_verified'),
                'causal':('all_cumulative_raw_factor_commit_digests_verified','all_admitted_information_and_arrivals_before_decision','no_old_factor_rescore'),
                'conditional_action_search':('all_selected_actions_raw_support_legal','bounded_search_gap_and_shared_budget_verified','own_selected_state_export_verified'),
                'fresh_state':('stored_states_and_chosen_outputs_checked',),
            }
            assert all(r[key] is True for key in required[kind])

def live(client,tid):
    task=client._api('tasks.get_by_id',{'task':tid})['task']
    assert task['id']==tid
    return task

def recover_or_create(client,parent,units,script):
    sha=digest(script.encode())
    label='-'.join(str(n) for n in units)
    name=f'V2V strict source join independently ready units {label} {sha[:14]}'
    file=f'strict-join-ready-{label}.py'
    matches=client._api('tasks.get_all',{'project':[parent['project']],'name':'^'+re.escape(name)+'$','only_fields':['id','name','status']})['tasks']
    assert len(matches)<=1
    if matches:
        child=matches[0]['id']
    else:
        child=client._api('tasks.clone',{'task':parent['id'],'new_task_name':name,'new_task_parent':parent['id']})['id']
    task=live(client,child)
    assert task['project']==parent['project'] and task['name']==name and child!=parent['id']
    if task['script']['diff']!=script or task['script']['entry_point']!=file:
        assert task['status']=='created' and task['script']['diff']==parent['script']['diff']
        assert task['script']['entry_point']==parent['script']['entry_point']
        client._api('tasks.edit',{'task':child,'script':dict(parent['script'],diff=script,entry_point=file)})
    task=live(client,child)
    assert task['script']['diff']==script and task['script']['entry_point']==file
    return child

def enqueue_created(client,tid):
    if tid == 'f634e9aaa0944f8ea53e15484446bc7b':
        coverage = ROOT / 'coverage-since-historical-69.json'
        if coverage.exists():
            for row in json.loads(coverage.read_bytes())['newly_joined']:
                if row['unit'] == 53 and row['join'] != tid:
                    completed = live(client, row['join'])
                    assert completed['status'] == 'completed'
                    proof = read_doc(client, metadata_for(completed, 'unit53-strict-six-check-join'))
                    assert proof['case_acceptance_verified'] and proof['database_sha256'] == row['database_sha256']
                    return
    if live(client,tid)['status']!='created':
        return
    response=client._api('tasks.enqueue',{'task':tid,'queue':PRIMARY})
    assert response['queued']==1
    t=live(client,tid)
    assert t['status'] in ('queued','in_progress','completed') and t['execution']['queue']==PRIMARY
    print('enqueued',tid,t['status'],flush=True)

def advance(client,root,submit):
    active = subset_batches(root,client.get_task)
    cpu4_config = CPU4.load_config()
    cpu4_units = set(cpu4_config['selected_units']) if cpu4_config else set()
    if cpu4_config:
        CPU4.validate_remote_config(cpu4_config, lambda tid: live(client, tid))
    assert client._api('queues.get_by_id',{'queue':PRIMARY})['queue']['name']=='GPU4-2080ti'
    for par,(units,pin) in BATCHES.items():
        task=live(client,par)
        src=task['script']['diff']
        assert digest(src.encode())==pin
        if task['status']!='created':
            continue
        assn,=[node for node in ast.parse(src).body if isinstance(node,ast.Assign)
               and getattr(node.targets[0],'id','')=='SPECS']
        specs=ast.literal_eval(assn.value)
        assert [s['unit'] for s in specs]==units
        complete={s['unit'] for s in specs if ready_case(client,s)}
        reserved=set()
        for child,(child_units,_) in active.items():
            if child in BATCHES or not set(child_units).issubset(units):
                continue
            if set(child_units).intersection(cpu4_units) and not CPU4.registered(root, child):
                continue  # A legacy created join cannot consume CPU4 identities.
            reserved.update(child_units)
            if submit and set(child_units)<=complete:
                enqueue_created(client,child)
        eligible=[n for n in units if n in complete-reserved]
        print(par,'pending',sorted(set(units)-complete),'newly eligible',eligible,flush=True)
        if not submit or not eligible:
            continue
        assert live(client,par)['status']=='created'
        use_cpu4 = set(eligible) <= cpu4_units
        assert use_cpu4 or set(eligible).isdisjoint(cpu4_units), 'Split mixed receipt routes before registration'
        if use_cpu4:
            body = CPU4.derive_registered_source(src, eligible, cpu4_config, stage_frozen_semantic_entry)
        else:
            base = src if eligible == units else derived_subset_source(src,units,eligible)
            body = stage_frozen_semantic_entry(base)
        child=recover_or_create(client,task,eligible,body)
        if use_cpu4:
            record = CPU4.make_record(par, pin, child, digest(body.encode()), eligible, cpu4_config)
            CPU4.register(root, record, lambda i:live(client,i), active, BATCHES, stage_frozen_semantic_entry)
        else:
            record=dict(parent=par,parent_sha256=pin,task=child,source_sha256=digest(body.encode()),units=eligible)
            register_subset(root,record,lambda i:live(client,i))
        enqueue_created(client,child)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dispatch',action='store_true')
    args=parser.parse_args()
    # Serialize local dispatchers, separately from the coverage collector's directory lock.
    with open(__file__,'rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        advance(ClearML(),ROOT,args.dispatch)
