"""Advance the registered unit 52 receipts and atomically extend the existing coverage."""
import fcntl
import json
import os
import tempfile
import time

from collect_revised_coverage import CoverageReader, ROOT, digest, encoded, verified_registrations
from prepare_control_census import enqueue_on_idle_four
from prepare_historical_join import prepare as prepare_join
from prepare_unit52_checks import main as prepare_checks, HOST


def wait_job(label):
    path=ROOT/f'historical-unit52-{label}-task.json'
    reg=json.loads(path.read_bytes())
    previous=None
    while True:
        c=CoverageReader()
        job=c.get_task(reg['task'])
        assert digest(job['script']['diff'].encode())==reg['source_sha256']
        keys=[a['key'] for a in job['execution'].get('artifacts',[]) if 'independent' in a['key'] or 'strict' in a['key']]
        state=(job['status'],keys)
        if state!=previous:print(label,job['id'],*state,flush=True)
        previous=state
        if state[0]=='completed':return
        if state[0]=='created':enqueue_on_idle_four(c,job['id'],pool_hosts={'GPU4-5090':HOST})
        elif state[0] not in ('in_progress','queued'):raise RuntimeError((label,state))
        time.sleep(25)


def publish():
    path=ROOT/'revised-coverage-index.json'
    decision=ROOT/'project-acceptance-reference.json'
    revision=digest(decision.read_bytes())
    reg=ROOT/'historical-unit52-join-task.json'
    entry,=verified_registrations([(52,reg,True)],revision)
    with decision.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        index=json.loads(path.read_bytes())
        assert index['reference_sha256']==revision and entry['unit']==52
        rows={r['unit']:r for r in index['joined']}
        assert len(rows)==index['confirmed_units']==len(index['joined'])
        if 52 in rows:
            assert rows[52]==entry
            return
        assert 52 in index['pending_ids']
        rows[52]=entry
        target=set(json.loads(decision.read_bytes())['units'])
        assert target==set(range(index['target_units'])) and set(index['pending_ids'])==target-(rows.keys()-{52})
        assert len({v['database_sha256'] for v in rows.values()})==len(rows)
        index.update(joined=[rows[n] for n in sorted(rows)],confirmed_units=len(rows),pending_ids=sorted(target-rows.keys()))
        for k in ('events','factor_rows'):index[k]=sum(row[k] for row in rows.values())
        with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f:
            f.write(encoded(index));f.flush();os.fsync(f.fileno())
        os.replace(f.name,path)
        assert json.loads(path.read_bytes())==index
        print('published',index['confirmed_units'],index['events'],index['factor_rows'],flush=True)


if __name__=='__main__':
    wait_job('raw')
    prepare_checks()
    wait_job('fresh-state')
    assert prepare_join(CoverageReader(),52)
    wait_job('join')
    publish()
