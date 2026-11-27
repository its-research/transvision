"""Bind the frozen 81 event schedules to published input inventories and check their availability.

Only source manifests, schedules and small registered receipts are read here.
Large archives and numerical database checks are handled on the Linux workers.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import tarfile
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request

ROOT = Path(__file__).resolve().parent
REPO = Path('/Volumes/Data/transvision')
ORIGINAL = Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023')
INPUTS = ORIGINAL / 'full-replay-deployment-inputs-20261024'
PUBLISHED = ORIGINAL / 'published-original-replay-inputs-authenticated-20261024'
RECEIPTS = ROOT.parent / 'V2V-clearml-readbacks-20261124'
sys.path.insert(0, str(RECEIPTS))
from collect_verified_coverage import ClearML, FILES, FILES_NETLOCS, INVENTORY, INVENTORY_SHA, digest, encoded, metadata_for

SEEDS = (1337, 2027, 3407)
PLAN_SHA = '49cc0fbb56649c3be797a59e07fcfa0af4a172329940aa1a64fd5d5599849ce5'
RUNTIME_SHA = 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
ORIGINAL_PACKS = {1337:'0162c7ab84444d0ed2589d8046e0df91d4eaaf9317d7d76b78c78b70e935a9ef',
                  2027:'55e12ef148f8fa1d03fb49a0cea90219e8caf50e4a0e884e6ab5ca6a8e04a777',
                  3407:'b14412301b768d21beda2028ad49e2682377a5b2c658dcb8e5dfe94b00d9bbb6'}
UNIT7 = '02fb34e987ff49398bc7bed33d618e44'
WITNESS = RECEIPTS/'units34-43-event47-frozen-and-candidate-readback.tar.gz'
PARTIAL = {34:('c2b0b9967d8744bb93662fd86adadb19','ccfcc6f2e8683dbf10d1d1b2b9c6ad5e8d663548e0cb7c52733a1fa9b43303a9'),
           43:('227e1d92b95840deb2790783da402f77','f49fc99b9ad1058cd1b71eb81ee3fa98b30a08187091099beae73a7331480988')}


def source_file(pin):
    path=Path(pin['path'])
    old=Path('/Users/lbin/transvision')
    if path.is_relative_to(old):
        path=REPO / path.relative_to(old)
    assert path.is_relative_to(REPO) or path.is_relative_to(ORIGINAL.parent)
    raw=path.read_bytes()
    assert digest(raw)==pin['sha256']
    return raw


def endpoint(client, url, size):
    src=urlsplit(url)
    assert src.scheme=='http' and src.netloc in FILES_NETLOCS and not src.fragment and not src.query
    req=Request(urlunsplit(('http',urlsplit(FILES).netloc,src.path,'','')),method='HEAD',
                headers={'Authorization':client.authorization,'Accept-Encoding':'identity'})
    with client.opener.open(req,timeout=20) as response:
        assert response.status==200 and int(response.headers['Content-Length'])==size
        return dict(method='HEAD',http_status=response.status,bytes=size)


def checked_receipt(client, task, pin):
    a=metadata_for(task,pin['key'])
    data=client.read_artifact(a)
    assert len(data)==a['content_size']==pin['bytes'] and digest(data)==a['hash']==pin['sha256']
    return json.loads(data)


def branch_inputs(client, source_document, units, histories):
    with tarfile.open(WITNESS) as archive:
        doc=json.load(archive.extractfile('manifest.json'))
    assert doc['frozen_acceptance_retained'] and not doc['formal_acceptance']
    refs=doc['registered_readbacks']
    orig={34:'63db6e2f92e44b1e85ab35cf4df39be9',43:'67175ab3dbe149a59d77606a8b710e8e'}
    req={x['task'] for x in refs} | {v[0] for v in PARTIAL.values()}
    api_tasks=client._api('tasks.get_all',{'id':sorted(req),'only_fields':['id','status','execution.artifacts']})['tasks']
    tasks={t['id']:t for t in api_tasks}
    assert set(tasks)==req
    result={}
    for unit in (34,43):
        tid=orig[unit]
        register=doc['candidate_checkpoints'][str(unit)]
        art,=[a for a in tasks[tid]['execution']['artifacts'] if a['hash']==register['sha256'] and a['content_size']==register['bytes']]
        terminal_key='unit34-terminal.json' if unit==34 else 'unit43-candidate-terminal.json'
        ref,=[r for r in refs if r['task']==tid and r['key']==terminal_key]
        terminal=checked_receipt(client,tasks[tid],ref)
        indkey='unit34-event47-independent-checkpoint-readback' if unit==34 else 'unit34-43-independent-CI-controls'
        ir,=[r for r in refs if r['key']==indkey]
        independent=checked_receipt(client,tasks[ir['task']],ir)
        if unit==34:
            assert independent['event47_checkpoint_independently_read_back'] and independent['archive']==register
            assert independent['terminal_sha256']==ref['sha256'] and independent['source']==tid
            assert terminal['historical_events_verified']==47 and terminal['committed_events']==48
            assert independent['candidate_db_sha256']==terminal['candidate_database_sha256']
            db=independent['candidate_db_sha256']
            head=independent['original_history_sha256']
        else:
            record=independent['reports']['43']
            assert record['event47_checkpoint_independently_read_back'] and terminal['previous_47_unchanged']
            assert terminal['outcome']=='committed_event47' and terminal['source_unchanged']
            db=terminal['database_copy_sha256']
            head=record['preceding_history_sha256']
        assert re.fullmatch(r'[0-9a-f]{64}',db) and re.fullmatch(r'[0-9a-f]{64}',head)
        original_id,pin=PARTIAL[unit]
        old=metadata_for(tasks[original_id],f'unit{unit}-failed-partial')
        assert old['hash']==pin
        entries=histories[unit]
        assert len(entries)==units[unit]['events']==221 and entries[47][0]==doc['event_id']==terminal['event_id']
        later=entries[48:]
        assert len(later)==173 and later[0][0].endswith(':000048') and later[-1][0].endswith(':000220')
        result[str(unit)]=dict(ordinal=47,event_id=entries[47][0],original_event_line_sha256=digest(entries[47][1]),
            frozen_prefix=dict(task=original_id,key=old['key'],sha256=pin,bytes=old['content_size'],
                               database_sha256=terminal['source_database_sha256'],original_committed_47_sha256=head,
                               endpoint=endpoint(client,old['uri'],old['content_size'])),
            candidate_checkpoint=dict(task=tid,key=art['key'],database_sha256=db,terminal_sha256=ref['sha256'],
                                      independent_receipt_task=ir['task'],independent_receipt_sha256=ir['sha256'],
                                      endpoint=endpoint(client,art['uri'],art['content_size']),**register),
            subsequent_event_ordinals=[48,220],subsequent_event_count=len(later),
            subsequent_schedule_bytes_sha256=digest(b''.join(raw for _,raw in later)))
    assert digest(WITNESS.read_bytes())==source_document['witness_bundle']['sha256']
    return result


def build(client):
    plan_bytes=(ROOT/'validation-plan.json').read_bytes()
    inventory_bytes=INVENTORY.read_bytes()
    assert digest(plan_bytes)==PLAN_SHA and digest(inventory_bytes)==INVENTORY_SHA
    full=json.loads(inventory_bytes)
    plan=json.loads(plan_bytes)
    assert full['complete_original_coverage'] and len(full['units'])==len(plan['units'])==81
    task=client._api('tasks.get_all',{'id':[UNIT7],'only_fields':['id','status','execution.artifacts']})['tasks'][0]
    ref=metadata_for(task,'actual-production-runtime-manifest')
    content=client.read_artifact(ref)
    assert task['status']=='completed' and len(content)==ref['content_size'] and digest(content)==ref['hash']==RUNTIME_SHA
    nominal=json.loads(content)['cases']
    totals=Counter()
    archive_sources={}
    case_rows=[]
    unit_rows={}
    histories={}
    for seed in SEEDS:
        published=json.loads((PUBLISHED/f'seed{seed}-readback.json').read_bytes())
        packed=(INPUTS/f'seed{seed}-readback.json').read_bytes()
        parts=json.loads(packed)
        assert published['name']==f'seed{seed}' and published['full_byte_readback_passed'] is True
        assert published['remote_sha256']==published['sha256']==parts['sha256']==ORIGINAL_PACKS[seed]
        assert parts['seed']==seed and published['remote_bytes']==published['bytes']==parts['bytes']
        assert f"/{parts['sha256']}/" in published['url']
        live=endpoint(client,published['url'],published['bytes'])
        assert parts['all_members_full_SHA_readback'] and parts['member_count']==len(parts['members'])
        members=parts['members']
        workload=(INPUTS/f'seed{seed}-deployment-plan.json').read_bytes()
        assert members['deployment-plan.json']==dict(bytes=len(workload),sha256=digest(workload))
        cases=json.loads(workload)['cases']
        b=cases[0]['original_bindings']
        ck=json.loads(source_file(b['checkpoint']))
        cm=json.loads(source_file(b['cache_manifest']))
        assert ck['seed']==seed and ck['data_split']=='train' and ck['fixture'] is False
        assert ck['weights']['sha256']==members['checkpoint/weights.pt']['sha256']
        assert cm['fixture'] is False and cm['gt_in_cache'] is False and cm['split']=='official_test'
        frames={f['frame_sha256']:f for f in cm['frames']}
        assert len(frames)==cm['frame_count']==len(cm['frames'])==3986
        covered_members={'cache/manifest.json'}
        for frame in frames.values():
            for kind in ('metadata','arrays'):
                m=frame[kind]
                assert Path(m['path']).name==m['path']
                name='cache/'+m['path']
                assert name not in covered_members and members[name]==dict(bytes=m['bytes'],sha256=m['sha256'])
                covered_members.add(name)
        assert covered_members=={k for k in members if k.startswith('cache/')}
        archive_sources[str(seed)]=dict(url=published['url'],sha256=parts['sha256'],bytes=parts['bytes'],
            historical_full_remote_readback_at=published['at'],historical_member_receipt_sha256=digest(packed),
            members=parts['member_count'],cache_frames=len(frames),weights_sha256=ck['weights']['sha256'],current_endpoint=live)
        for case in cases:
            bound=case['original_bindings']
            assert bound in nominal and case['seed']==bound['seed']==seed
            assert bound['checkpoint']==b['checkpoint'] and bound['cache_manifest']==b['cache_manifest']
            src={}
            for field, name in (('configuration',case['configuration']),('schedule',case['schedule']),
                                ('nominal_admission',case['nominal_admission']),('checkpoint','checkpoint/checkpoint.json'),
                                ('cache_manifest','cache/manifest.json')):
                assert members[name]['sha256']==bound[field]['sha256']
                if field not in ('cache_manifest','checkpoint'):
                    src[field]=source_file(bound[field]); assert len(src[field])==members[name]['bytes']
            lines=src['schedule'].splitlines(keepends=True)
            events=[json.loads(line) for line in lines]
            assert len(events)==case['events']==bound['events']==1993
            indices=defaultdict(list)
            tokens=set()
            sides=Counter()
            for i,e in enumerate(events):
                indices[e['sequence_id']].append(i)
                for de in e['deliveries']:
                    h=de['frame_sha256']
                    assert h in frames and h not in tokens and de['sequence_id']==e['sequence_id']
                    assert de['arrival_us']<=e['decision_us']
                    assert de['side'] in ('vehicle-side','infrastructure-side')
                    tokens.add(h);sides[de['side']]+=1
            assert len(indices)==case['sequences']==bound['sequences']==9
            subset=[(u,row) for u,row in enumerate(full['units']) if row['seed']==seed and row['case_index']==case['case_index']]
            assert len(subset)==9 and {r['sequence_id'] for _,r in subset}==set(indices)
            assert len({e['event_id'] for e in events})==len(events)
            for unit,row in subset:
                pv=plan['units'][unit];assert pv['unit']==unit
                for k in pv.keys()-{'unit'}:assert row[k]==pv[k]
                ids=indices[row['sequence_id']]
                assert ids==row['event_indices'] and len(ids)==row['events']
                assert all(row[k]==bound[field]['sha256'] for k,field in [('full_schedule_sha256','schedule'),('configuration_sha256','configuration'),('checkpoint_sha256','checkpoint'),('cache_manifest_sha256','cache_manifest')])
                original=[lines[i] for i in ids]
                partition=digest(b''.join(original))
                assert partition==row['partition_original_bytes_sha256']
                deliveries=[de for i in ids for de in events[i]['deliveries']]
                factor_rows=sum(frames[de['frame_sha256']]['detections'] for de in deliveries)
                assert factor_rows==row['expected_original_factor_rows']
                unit_rows[str(unit)]=dict(seed=seed,delay_us=row['delay_us'],sequence_id=row['sequence_id'],case_index=case['case_index'],
                    events=len(original),deliveries=len(deliveries),expected_factor_rows_from_cache_manifest=factor_rows,
                    original_partition_sha256=partition,first_event=events[ids[0]]['event_id'],last_event=events[ids[-1]]['event_id'])
                totals.update(events=len(original),deliveries=len(deliveries),factor_rows=factor_rows)
                if unit in (34,43):histories[unit]=[(events[i]['event_id'],lines[i]) for i in ids]
            case_rows.append(dict(seed=seed,case_index=case['case_index'],delay_us=subset[0][1]['delay_us'],
                complete_schedule_sha256=bound['schedule']['sha256'],configuration_sha256=bound['configuration']['sha256'],
                nominal_admission_sha256=bound['nominal_admission']['sha256'],checkpoint_sha256=bound['checkpoint']['sha256'],
                cache_manifest_sha256=bound['cache_manifest']['sha256'],events=len(events),deliveries=dict(sides)))
    assert set(unit_rows)=={str(n) for n in range(81)} and len(case_rows)==9
    assert totals['events']==plan['total_events']==full['events'] and totals['factor_rows']==plan['total_factor_rows']==full['factor_rows']
    branches=branch_inputs(client,plan,full['units'],histories)
    return dict(scope='Original input metadata bound to published packages, registered candidate checkpoint sources and complete event partitions',
        plan_sha256=PLAN_SHA,execution_inventory_sha256=INVENTORY_SHA,actual_runtime_manifest=dict(task=UNIT7,sha256=RUNTIME_SHA),
        totals=dict(totals),archive_sources=archive_sources,original_schedules=case_rows,units=unit_rows,revision_checkpoint_inputs=branches,
        input_archives_rehashed_this_run=False,numerical_features_or_covariances_recomputed_this_run=False,
        all81_candidate_consistency_proven=False,added_formal_units=0)


def main():
    if not __debug__:
        raise ValueError('Assertions must be enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    doc=build(ClearML())
    # Preserve the time of the first complete observation on repeated checks.
    snapshot=dict(doc,observed_at=datetime.now(timezone.utc).isoformat())
    with NamedTemporaryFile(dir=args.output.parent) as f:
        f.write(encoded(snapshot));f.flush();os.fsync(f.fileno())
        try:os.link(f.name,args.output)
        except FileExistsError:pass
    previous=json.loads(args.output.read_bytes());previous.pop('observed_at')
    assert previous==doc
    print(len(doc['units']), 'units', doc['totals'], 'later events', {u:r['subsequent_event_count'] for u,r in doc['revision_checkpoint_inputs'].items()})

if __name__=='__main__':
    main()

