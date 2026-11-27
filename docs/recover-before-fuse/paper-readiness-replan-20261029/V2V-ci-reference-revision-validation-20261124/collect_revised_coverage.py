"""Collect verified unchanged-case joins and completed revised-archive strict joins."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
import tempfile
import time
from urllib.error import URLError
from prepare_control_census import ClearML, ROOT, digest, encoded, metadata_for, save_once
from prepare_revised_join import PARENT as JOIN_PARENT
from collect_revised_unit_receipts import FLAGS


def read_with_timeout_retry(read, *args):
    for attempt in range(3):
        try:
            return read(*args)
        except (TimeoutError, URLError) as exc:
            if not isinstance(getattr(exc, 'reason', exc), TimeoutError) or attempt == 2:
                raise
            time.sleep(1 + attempt)


class CoverageReader(ClearML):
    def _api(self, method, payload):
        if method in ('auth.login', 'tasks.get_all', 'tasks.get_by_id'):
            return read_with_timeout_retry(super()._api, method, payload)
        return super()._api(method, payload)

    def read_artifact(self, metadata):
        return read_with_timeout_retry(super().read_artifact, metadata)


def document(c, task, key):
    art = metadata_for(task,key)
    raw = c.read_artifact(art)
    assert len(raw)==art['content_size'] and digest(raw)==art['hash']
    return json.loads(raw),raw


def validate_join(c, n, reg, revision, historical, read_result):
    proof,raw=read_result(f'unit{n}-strict-six-check-join')
    summary,_=read_result('strict-join-summary')
    assert summary['verified_cases']==[proof] and summary['failed']==summary['pending']==[]
    assert proof['unit']==n and proof['cases']==1 and proof['case_acceptance_verified'] is True
    assert proof['reference_sha256']==revision and set(proof['sources'])==set(FLAGS)
    bind,body=read_result(f'unit{n}-reopened-fresh-state-binding')
    assert digest(body)==proof['reopened_binding_sha256'] and bind['database_sha256']==proof['database_sha256']
    assert bind['numerical_receipt']==proof['sources']['fresh_state'] and bind['reference_sha256']==revision
    assert proof['events']==bind['per_rank_coverage']['events'] and proof['rows']>0
    for kind,ref in proof['sources'].items():
        source=c.get_task(ref['task'])
        a=metadata_for(source,f'unit{n}-independent-{kind}')
        assert a['key']==ref['key'] and a['hash']==ref['sha256'] and a['content_size']==ref['bytes']
    if historical:
        from join_direct_historical_receipts import historical_source
        row,review = historical_source(c,n)
        _, review_task, review_sha = review
        assert reg['review_sha256'] == proof['prior_ci_review_sha256'] == review_sha
        readback = reg['readback']
        rec, receipt_bytes = document(c,c.get_task(readback['task']),readback['key'])
        assert len(receipt_bytes) == readback['bytes'] and digest(receipt_bytes) == readback['sha256']
        assert proof['archive_readback_sha256'] == readback['sha256']
        assert proof['producer'] == row['producer'] and proof['archive'] == row['archive']
        assert rec['prior_ci_review_task'] == review_task['id'] and rec['prior_ci_review_sha256'] == review_sha
        if n in (35,62,80):
            from prepare_resumed_archive_readbacks import registration_path
            archive_reg=json.loads(registration_path('final-archive-readback').read_bytes())
            source_task=c.get_task(archive_reg['task'])
            assert digest(source_task['script']['diff'].encode())==archive_reg['source_sha256'] and source_task['status']=='completed'
            original,original_bytes=document(c,source_task,f'unit{n}-independent-archive-readback')
            original_ref=dict(task=source_task['id'],key=f'unit{n}-independent-archive-readback',
                              bytes=len(original_bytes),sha256=digest(original_bytes))
            ci_key=f'unit{n}-resumed-ci-review'
            ci_artifact=metadata_for(review_task,ci_key)
            ci_ref=dict(task=review_task['id'],key=ci_key,bytes=ci_artifact['content_size'],sha256=review_sha)
            assert original['archive']==dict(row['archive'],task=row['producer'])
            assert original['all_event_ids_and_serialized_outputs_verified'] is True
            assert rec==dict(original,archive=row['archive'],original_readback=original_ref,numerical_review=ci_ref,
                             prior_ci_review_task=review_task['id'],prior_ci_review_sha256=review_sha)
            assert readback['task']==proof['sources']['fresh_state']['task']
        assert rec['unit'] == n and rec['producer'] == row['producer'] and rec['archive'] == row['archive']
        assert rec['database']['sha256'] == proof['database_sha256'] == row['database']['sha256']
        assert rec['events'] == proof['events'] == row['case']['events']
        assert rec['factor_rows'] == proof['rows'] == row['case']['expected_original_factor_rows']
    return proof, raw


def verified_registrations(registrations, revision):
    c = CoverageReader()
    for n, registration, historical in registrations:
        if not registration.exists():
            continue
        reg=json.loads(registration.read_bytes())
        task=c.get_task(reg['task'])
        assert digest(task['script']['diff'].encode())==reg['source_sha256']
        assert task['parent']==reg['parent']==JOIN_PARENT and reg['reference_sha256']==revision
        if task['status']!='completed':
            continue
        if reg.get('tested_3090_groups'):
            from rolling_direct_ci import POOL_WORKERS
            assert reg['tested_3090_groups'] == list(POOL_WORKERS)
            if task['last_worker'] in POOL_WORKERS:
                admission,_=document(c,task,'four-device-container-check')
                assert admission['worker']==task['last_worker'] and admission['cuda_checks']==4
                assert len(admission['devices'])==4 and all('3090' in name for name in admission['devices'])
            else:
                assert task['last_worker'] in ('10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7')
        proof, raw = validate_join(c, n, reg, revision, historical, lambda key: document(c, task, key))
        dest=ROOT/'revised-receipt-readbacks'/f'unit{n}-joined-{digest(raw)}.json'
        save_once(dest,raw)
        yield dict(unit=n,mode='revised_archive_six_check_join',task=task['id'],
                        database_sha256=proof['database_sha256'],events=proof['events'],factor_rows=proof['rows'],
                        proof=str(dest.relative_to(ROOT)),sha256=digest(raw))


def main():
    assert __debug__
    c=CoverageReader()
    decision=(ROOT/'project-acceptance-reference.json').read_bytes()
    revision=digest(decision)
    units=set(json.loads(decision)['units'])
    assert units==set(range(81))
    base=ROOT/'revised-direct-historical-joins'
    existing=json.loads((base/'coverage-index.json').read_bytes())
    assert existing['reference_sha256']==revision
    entries={}
    for row in existing['joins']:
        source=ROOT/row['proof']
        assert source.parent==base and source.name==f"unit{row['unit']}-revised-source-join.json"
        raw=source.read_bytes()
        proof=json.loads(raw)
        n=row['unit']
        assert digest(raw)==row['sha256'] and proof['reference_sha256']==revision
        assert proof['unit']==n and n not in entries and set(proof['reports'])==set(FLAGS)
        assert (row['events'],row['factor_rows'])==(proof['events'],proof['factor_rows'])
        entries[n]=dict(row,mode='historical_six_checks_and_verified_unchanged_ci',
                        database_sha256=proof['database_sha256'])
    assert len(entries)==existing['confirmed_units']
    registrations = [(n, ROOT/f'revised-unit{n}-join-task.json', False) for n in (34,43)]
    for path in sorted(ROOT.glob('historical-unit*-join-task.json')):
        n = json.loads(path.read_bytes())['unit']
        assert n in units and path.name == f'historical-unit{n}-join-task.json'
        registrations.append((n, path, True))
    from join_216_collect import existing_readbacks
    external = existing_readbacks(revision)
    assert not entries.keys() & external.keys()
    entries.update(external)
    registrations = [item for item in registrations if item[0] not in external]
    # Each reader owns its connection and task cache. Only the main thread publishes the index.
    groups = [registrations[offset::4] for offset in range(4)]
    def read_group(group):
        return list(verified_registrations(group, revision))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for results in pool.map(read_group, groups):
            for entry in results:
                assert entry['unit'] not in entries
                entries[entry['unit']] = entry
    from join_resumed_ci_receipts import collect_unchanged_resumed
    resumed = collect_unchanged_resumed(c,revision)
    assert not entries.keys() & resumed.keys()
    entries.update(resumed)
    from join_reviewed_roundoff import joined53
    entries[53] = joined53(c, revision)
    assert entries.keys()<=units and len({e['database_sha256'] for e in entries.values()})==len(entries)
    index=dict(reference_sha256=revision,target_units=len(units),confirmed_units=len(entries),
               events=sum(e['events'] for e in entries.values()),factor_rows=sum(e['factor_rows'] for e in entries.values()),
               joined=[entries[n] for n in sorted(entries)],pending_ids=sorted(units-entries.keys()))
    target=ROOT/'revised-coverage-index.json'
    if target.exists():
        old=json.loads(target.read_bytes())
        assert old['reference_sha256']==revision and all(entries.get(e['unit'])==e for e in old['joined'])
    with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as temp:
        temp.write(encoded(index));temp.flush();os.fsync(temp.fileno())
    os.replace(temp.name,target)
    print('confirmed',sorted(entries),'events',index['events'],'factor rows',index['factor_rows'])


if __name__=='__main__':
    with (ROOT/'project-acceptance-reference.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
