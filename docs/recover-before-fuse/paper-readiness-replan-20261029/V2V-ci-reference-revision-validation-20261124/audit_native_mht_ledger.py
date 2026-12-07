"""Independently read native V2V MHT databases using the existing scan auditor."""
import hashlib
from collections import defaultdict
import json
import re
import sqlite3
from contextlib import closing

from tools.event_track_v2x.audit_mht_validation import digest, inspect_sequence


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inspect_native_mht(root, schedule, expected_events=1993, expected_sequences=9, *, fixture=False):
    receipt = json.loads((root/'receipt.json').read_bytes())
    plan = json.loads((root/'plan.json').read_bytes())
    if (receipt['status'] != 'software_replay_completed' or receipt['fixture'] is not fixture
            or receipt['completed_events'] != len(schedule) or len(schedule) != expected_events):
        raise ValueError('complete native replay required')
    if (plan['configuration']['method'] != 'mht' or plan['fixture'] is not fixture
            or plan['protocol']['dataset'] != 'v2v4real' or plan['protocol']['split'] != 'official_test'
            or plan['protocol']['evaluation_class'] != 'vehicle'):
        raise ValueError('frozen native vehicle MHT plan required')
    if plan['events_sha256'] != digest(schedule):
        raise ValueError('native MHT event schedule differs from replay plan')
    for filename in ('plan.json', 'predictions.jsonl', 'audit.jsonl', 'timings.json'):
        if sha(root/filename) != receipt['files'][filename]:
            raise ValueError('MHT replay file differs from receipt')
    records = defaultdict(list)
    timings = json.loads((root/'timings.json').read_bytes())
    with (root/'predictions.jsonl').open() as p, (root/'audit.jsonl').open() as a:
        for ordinal, (event, prediction, tracking, timing) in enumerate(
            zip(schedule, map(json.loads,p), map(json.loads,a), timings, strict=True)
        ):
            if timing['event'] != ordinal:
                raise ValueError('native MHT timing order differs')
            elapsed = timing['seconds']
            frame_timing = dict(sequence_id=event['sequence_id'],frame_id=event['frame_id'],
                                box_reference_timestamp_us=event['reference_us'],
                                decision_timestamp_us=event['decision_us'],
                                step_seconds=elapsed,frame_seconds=elapsed)
            records[event['sequence_id']].append((event,prediction,{'tracking':tracking},frame_timing))
    if (len(records)!=expected_sequences or set(records)!=set(receipt['completed_sequences'])
            or set(records)!=set(receipt['databases'])):
        raise ValueError('native MHT sequence inventory differs')
    audited = {}
    for sequence, group in records.items():
        item = receipt['databases'][sequence]
        filename = item['path']
        if not re.fullmatch(r'sequence-[0-9]+\.sqlite', filename):
            raise ValueError('unexpected native MHT database path')
        path = root/filename
        pin = item['sha256']
        if path.is_symlink() or sha(path)!=pin:
            raise ValueError('native MHT database differs from receipt')
        with closing(sqlite3.connect(path.absolute().as_uri()+'?mode=ro',uri=True)) as db:
            db.execute('PRAGMA query_only=ON')
            config, = db.execute("SELECT v FROM meta WHERE k='config'").fetchone()
            config=json.loads(config)
        if (config['state']!=plan['configuration']['state']
                or any(config[name]!=value for name,value in plan['configuration']['limits'].items())):
            raise ValueError('native MHT tested configuration differs from database')
        head=dict(frames=len(group),prediction_sha256=group[-1][1]['commit_sha256'])
        audited[sequence]=inspect_sequence(path,sequence,head,iter(group),config,native_schedule=True)
        if sha(path)!=pin:
            raise ValueError('native MHT database changed during readback')
    return dict(events=sum(row['frames'] for row in audited.values()),sequences=audited,
                raw_factor_ledger_reconstructed=True,retained_alias_weights_reconstructed=True,
                published_ID_lifecycle_reconstructed=True,fixture=fixture)
