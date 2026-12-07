"""Read a registered sequence diagnostic against its frozen schedule and SQLite commits."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tarfile
from tempfile import TemporaryDirectory

from collect_native_m1 import file_digest
from dispatch_native_geometry import OUT, ROOT
from dispatch_native_m1_readback import worker_inputs
from prepare_control_census import ClearML, metadata_for

TASK = '47921459f2b5434389d6ea9a47315672'


def read(client, archive, group, sequence, task_id=TASK, *, require_detail=False):
    task = client.get_task(task_id)
    if sequence not in worker_inputs(task, 'TARGETS')[group]:
        raise ValueError('sequence not assigned to this validation')
    prefix = task_id == '3af7d376a50a43e29f87d33b52d73214'
    kind = 'prefix' if prefix else 'validation'
    key = f'geometry-{kind}-{group}-{sequence}'
    meta = metadata_for(task, key)
    if archive.stat().st_size != meta['content_size'] or file_digest(archive) != meta['hash']:
        raise ValueError('diagnostic archive differs from registered artifact')
    base = OUT/'native-m1.tar.gz'
    if file_digest(base) != worker_inputs(task)['base']['sha256']:
        raise ValueError('base schedule package differs')
    with tarfile.open(base) as tar:
        spec = json.load(tar.extractfile('inputs.json'))[group]
        raw = tar.extractfile(spec['schedule']).read()
        if hashlib.sha256(raw).hexdigest() != spec['schedule_sha256']:
            raise ValueError('schedule digest mismatch')
    events = [e for e in map(json.loads,raw.splitlines()) if e['sequence_id']==sequence]
    if prefix:
        pins, = (r for r in json.loads((OUT/'geometry-seed1337-prefix-replay-pins.json').read_bytes())
                 if r['cohort']==group and r['sequence']==sequence)
        if len(events)!=310 or pins['events']!=(272,272,273)[group]:
            raise ValueError('prefix schedule boundary differs')
        events=events[:pins['events']]
        require_detail=True
    with TemporaryDirectory(dir=archive.parent) as scratch, tarfile.open(archive) as tar:
        members = tar.getmembers()
        if len({m.name for m in members}) != len(members):
            raise ValueError('duplicate archive member')
        for member in members:
            if member.isdir() and member.name=='output':
                continue
            path=Path(member.name)
            if not member.isfile() or path.parent!=Path('output') or path.name in ('.','..'):
                raise ValueError('invalid diagnostic member')
            with tar.extractfile(member) as src, (Path(scratch)/path.name).open('xb') as dst:
                shutil.copyfileobj(src,dst)
        folder=Path(scratch)
        plan=json.loads((folder/'plan.json').read_bytes())
        schedule_digest=hashlib.sha256(json.dumps(events,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        forest='transvision/models/event_track_v2x/persistent_forest.py'
        inputs=json.loads((ROOT/'native-baseline-input-audit.json').read_bytes())
        reference,=[row for row in inputs['groups'] if row['seed']==1337 and row['delay_us']==group*100000]
        if (plan['events_sha256']!=schedule_digest or plan['expected_sequences']!=[sequence]
                or plan['expected_events']!=len(events) or plan['fixture'] is not False
                or plan['model_binding']['cohort']!=group or plan['cache_sha256']!=spec['cache_sha256']
                or plan['configuration']!=reference['geometry_configuration']
                or plan['source_sha256'][forest]!='37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe'):
            raise ValueError('diagnostic plan differs from the frozen cohort or candidate source')
        with closing(sqlite3.connect((folder/'sequence-0.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
            if db.execute('PRAGMA quick_check').fetchone()!=('ok',):
                raise ValueError('invalid sequence database')
            ids=[]
            with (folder/'predictions.jsonl').open('rb') as preds, (folder/'audit.jsonl').open('rb') as audits:
                commits=db.execute('SELECT event_id,prediction,audit FROM events ORDER BY ordinal')
                for (event_id,pred,audit),pred_line,audit_line in zip(commits,preds,audits,strict=True):
                    if pred_line!=pred+b'\n' or audit_line!=audit+b'\n':
                        raise ValueError('prediction or audit stream differs from SQLite commit')
                    ids.append(event_id)
        if ids != [e['event_id'] for e in events[:len(ids)]]:
            raise ValueError('database commit order differs from frozen schedule')
        details = {}
        if prefix:
            if {name:file_digest(folder/name) for name in ('predictions.jsonl','audit.jsonl')}!=pins['streams']:
                raise ValueError('prefix replay differs from original committed streams')
            from math import isfinite
            timings=json.loads((folder/'timings.json').read_bytes())
            if (len(timings)!=len(events) or any(t['event']!=i or type(t['seconds']) not in (float,int)
                    or not isfinite(t['seconds']) or t['seconds']<0 for i,t in enumerate(timings))):
                raise ValueError('prefix replay timing coverage differs')
            details.update(scope='prefix', full_sequence_events=310, original_archive_sha256=pins['archive_sha256'],
                           timings_sha256=file_digest(folder/'timings.json'))

        failure=folder/'failure.json'
        if failure.is_file():
            record=json.loads(failure.read_bytes())
            if record['completed_events']!=len(ids) or (folder/'receipt.json').exists():
                raise ValueError('failure record inconsistent with database')
        else:
            record=json.loads((folder/'receipt.json').read_bytes())
            names = {'plan.json', 'predictions.jsonl', 'audit.jsonl', 'timings.json', 'resources.json'}
            if record['files'] != {name: file_digest(folder/name) for name in names}:
                raise ValueError('sequence payload differs from the completed replay receipt')
            if (record['completed_events']!=len(events) or len(ids)!=len(events)
                    or record['completed_sequences']!=[sequence]
                    or record['databases'][sequence]['sha256']!=file_digest(folder/'sequence-0.sqlite')):
                raise ValueError('completion receipt inconsistent with database')
            if require_detail:
                detail = json.loads((folder/'geometry-sequence-detail.json').read_bytes())
                calls, fallbacks = detail['calls'], detail['fallbacks']
                if (type(calls) is not int or type(fallbacks) is not int
                        or not 0 <= fallbacks <= calls
                        or detail['events'] != len(events)
                        or detail['schedule_sha256'] != schedule_digest
                        or detail['replay_receipt'] != record
                        or detail['replay_receipt_sha256'] != file_digest(folder/'receipt.json')
                        or detail['database_sha256'] != record['databases'][sequence]['sha256']):
                    raise ValueError('sequence CI detail inconsistent with replay receipt')
                details.update(ci_calls=calls, ci_fallbacks=fallbacks)
        return dict(task=task_id,cohort=group,sequence=sequence,committed=len(ids),total=len(events),
                    next_event=events[len(ids)]['event_id'] if len(ids)<len(events) else None,
                    error=record.get('error'),archive_sha256=meta['hash'],**details)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('group',type=int)
    parser.add_argument('sequence')
    args=parser.parse_args()
    print(json.dumps(read(ClearML(),args.archive.resolve(),args.group,args.sequence),indent=2))
