"""Read-only admission for the isolated unit 14 event 273 diagnostic."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tarfile

HASHES={
    'single-event-contract.json':'a83d82a28a2eddf38c3a0a4533ccf79db99222f58789826228be74a86943bd3f',
    'run_single_event.py':'4c35f06c6d069a6e9da996ffd90721367551acff676bea7bc1a0336c281cfef3',
    'single_event_common.py':'179281091b71e95812c9c070ee3d3d3ab90d6dd78cb6a6256b0fa6f042220166',
    'verify_reopen.py':'8ff9f57ff66ddb2db15750cdb46a1d6a78311bb21f1d50a4f6fb1c0710e4894f',
    'shared_retired_prefix_tracker.py':'4887747e0f91db341f3a34286d0f1396cf0cbdf7686ef5be91edc365d12f35cc',
    'runtime-reopen.json':'df3532b5c7c4863ab6b18abb2a341de301f15d8f8d9d3219bc34116ab8ef25b4',
    'verified-input.json':'0dce58aa7e8a5157dd188b111ab4ae67f46b43394e4014a073550b9254737354',
}
LINE='a9e903e958758354b06fd513c5002d57da2869cdbefdacb7e6e8d0ab42d390f3'
BUDGET=dict(prefix=1000000,frontier=65536,replay_operations=65536)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def bind(template,reopen):
    for name,pin in HASHES.items():
        directory=template if name in ('single-event-contract.json','run_single_event.py','single_event_common.py') else reopen
        assert sha(directory/name)==pin, name
    for parent in (template,reopen):
        sys.path.insert(0,str(parent.resolve()))
    from single_event_common import selected_event, database_head
    from verify_reopen import history_digest, verified_runtime
    verified_runtime()
    return selected_event,database_head,history_digest


def target(lines,contract,selected_event):
    unit=contract['unit']
    assert unit['events']==310 and contract['resume_from_ordinal']==273
    events,event=selected_event(lines,unit,273)
    raw=lines[unit['event_indices'][273]]
    assert hashlib.sha256(raw).hexdigest()==LINE and len(event['deliveries'])==2
    assert event['event_id']==contract['event']['event_id'][:-3]+'273'
    return events,event


def preflight(template,reopen,source):
    template,reopen,source=(path.resolve() for path in (template,reopen,source))
    selected,head,history=bind(template,reopen)
    contract=read(template/'single-event-contract.json')
    pins=read(reopen/'verified-input.json')
    before=read(reopen/'runtime-reopen.json')
    assert before['budget']==BUDGET and before['reopened'] and before['events_preserved']==273
    assert contract['runtime_sources']==pins['runtime_sources']
    assert sha(source/'actual-production-runtime-manifest')==contract['actual_runtime_manifest']['sha256']
    archived=source/'physical-event272-registered-readback'
    result=archived/'unpacked/output'
    original=result/'diagnostic-copy.sqlite'
    assert sha(archived/'independent-readback.json')==pins['independent_readback_sha256']
    assert sha(result/'terminal.json')==pins['terminal_sha256']
    assert original.stat().st_size==pins['sqlite']['bytes'] and sha(original)==pins['sqlite']['sha256']
    assert contract['original_database']==pins['sqlite'] and before['original_checkpoint_sha256']==pins['sqlite']['sha256']
    assert head(original)==contract['original_database_head']
    archive=source/'seed1337-original-replay-inputs.tar.gz'
    package=next(p for p in contract['input_packages'] if p['name']=='seed1337')
    assert archive.stat().st_size==package['bytes'] and sha(archive)==package['sha256']
    required=contract['input_members']
    seen=set()
    schedule=contract['original_case']['schedule']
    with tarfile.open(archive,mode='r|gz') as tar:
        for member in tar:
            if member.isdir(): continue
            assert member.isfile() and member.name in required and member.name not in seen
            pin=required[member.name]
            assert member.size==pin['bytes']
            with tar.extractfile(member) as stream:
                if member.name==schedule:
                    raw=stream.read()
                    lines=raw.splitlines(keepends=True)
                    digest=hashlib.sha256(raw).hexdigest()
                else:
                    digest=hashlib.file_digest(stream,'sha256').hexdigest()
            assert digest==pin['sha256'],member.name
            seen.add(member.name)
    assert seen==set(required)
    events,event=target(lines,contract,selected)
    with sqlite3.connect(original.as_uri()+'?mode=ro&immutable=1',uri=True) as db:
        assert db.execute('PRAGMA quick_check').fetchall()==[('ok',)]
        assert history(db)==contract['verified_history_sha256']==before['verified_history_sha256']
        expected=[(events[i]['event_id'],) for i in contract['unit']['event_indices'][:273]]
        assert db.execute('SELECT event_id FROM events ORDER BY ordinal').fetchall()==expected
        assert db.execute('SELECT count(*) FROM events WHERE event_id=?',(event['event_id'],)).fetchone()==(0,)
    return dict(unit=14,event_ordinal=273,event_id=event['event_id'],next_event_line_sha256=LINE,
                archive_sha256=package['sha256'],input_members_verified=len(seen),runtime_files_verified=len(pins['runtime_sources']),
                original_checkpoint=pins['sqlite'],committed_history_verified=273,history_sha256=contract['verified_history_sha256'],
                previous_event=expected[-1][0],prefix_rows_byte_equal=before['prefix_rows_byte_equal'],
                verified_starting_ledger=before['ledger'],budget=BUDGET,permitted_event_calls=1,
                production_enqueued=False,event_replay_executed=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('template','reopen','source'): parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(preflight(args.template,args.reopen,args.source),indent=2))
