"""Prepare, register or release the first historical CI path census in ClearML."""
import argparse
import base64
import fcntl
import gzip
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import textwrap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'V2V-clearml-readbacks-20261124'))
from collect_verified_coverage import ClearML as ReadbackClient, digest, encoded, metadata_for
from v2v_worker_batch import require_batch


class ClearML(ReadbackClient):
    def _api(self, method, payload):
        if method=='tasks.enqueue':
            job=super()._api('tasks.get_by_id',{'task':payload['task']})['task']
            require_batch(job)
        return super()._api(method,payload)


SAMPLE = '31be3a524b6c4db6ba141849aa8f0d54'
SAMPLE_SCRIPT = '73ebc11e4d9c9405fffb40688b413ad711d48453242556f950f5f994dc704c34'
# The A100 variant adds only two qualified worker IDs to the frozen placement check.
REGISTERED_SAMPLE_SCRIPTS = (SAMPLE_SCRIPT, 'cd5e9dd8c738001d803da906be3a7b953c68fb03582f4ab6edd19d355ab09706')

BINDINGS_SHA = '583100247c4078ec6f4a2c050cfc8909ec094637b0462f21cb7f99c61c70ac77'
ELIGIBLE_POOLS = {'GPU4-5090':'10.100.34.130-5090', 'GPU4-2080ti':'ubuntu26-2'}
UNIT = 52

WORKER = r"""
import base64, gzip, hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile
from pathlib import Path
from urllib.parse import urlsplit
import requests
from clearml import Task
from clearml.backend_api.session import Session

def checked_download(parent, key, pin, dest):
    art = parent.artifacts[key]
    assert (art.hash, art.size) == (pin['sha256'], pin['bytes'])
    url = urlsplit(art.url)
    assert url.scheme=='http' and url.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    assert not url.query and not url.fragment
    headers = Session().add_auth_headers({'Accept-Encoding':'identity'})
    h = hashlib.sha256()
    with requests.get(art.url, headers=headers, stream=True, allow_redirects=False, timeout=(15,120)) as res:
        assert res.status_code == 200
        with dest.open('xb') as out:
            for block in res.iter_content(1024**2):
                assert out.tell()+len(block)<=pin['bytes']
                out.write(block)
                h.update(block)
            assert out.tell()==pin['bytes'] and h.hexdigest()==pin['sha256']

def verify_predecessor():
    sample = Task.get_task(task_id=SAMPLE_TASK)
    assert getattr(sample.status, 'value', sample.status) == 'completed'
    art = sample.artifacts['ci-reference-revision-samples']
    assert 0 < art.size <= 200000
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)/'sample.json'
        checked_download(sample,'ci-reference-revision-samples',dict(bytes=art.size,sha256=art.hash),dest)
        report=json.loads(dest.read_bytes())
    assert report['plan_sha256']==PLAN_SHA and report['witness_sha256']==WITNESS_SHA
    assert report['scope']=='isolated event 000047 witnesses' and set(report['reports'])=={'34','43'}
    assert all(r['all_nine_means_and_full_covariance_match_QR'] is True for r in report['reports'].values())
    return art.hash

def run():
    assert __debug__ and sys.platform == 'linux'
    task=Task.init()
    worker=Task.get_task(task_id=task.id).data.last_worker
    assert worker in ('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7','10.100.34.130-5090:gpu0,1,2,3','10.100.34.130-5090:gpu4,5,6,7')
    sample_hash=verify_predecessor()
    with tempfile.TemporaryDirectory(prefix='v2v-ci-control52-', dir='/clearml_agent_cache') as work:
        d=Path(work)
        for key,(sha,b64) in FILES.items():
            raw=gzip.decompress(base64.b64decode(b64,validate=True))
            assert hashlib.sha256(raw).hexdigest()==sha
            (d/key).write_bytes(raw)
        binding=json.loads((d/'bindings.json').read_bytes())
        row,=[r for r in binding['source_bound_units'] if r['unit']==UNIT]
        producer=Task.get_task(task_id=row['task'])
        pin=row['archive']; dbpin=row['registered_db']
        assert shutil.disk_usage(d).free > pin['bytes'] + dbpin['bytes'] + 32*1024**2
        archive=d/'registered.tar.gz'; db=d/'sequence-0.sqlite'
        checked_download(producer,pin['key'],pin,archive)
        with tarfile.open(archive,'r|gz') as bundle:
            contents=set();found=False
            for item in bundle:
                path=Path(item.name)
                assert not path.is_absolute() and '..' not in path.parts and item.name not in contents
                contents.add(item.name)
                assert item.isdir() or item.isfile()
                if item.isfile() and path.name=='sequence-0.sqlite':
                    assert not found and item.size==dbpin['bytes']
                    with bundle.extractfile(item) as source, db.open('xb') as out:
                        shutil.copyfileobj(source,out,1024**2)
                    assert db.stat().st_size==item.size
                    found=True
        assert found
        print('archive and database located for unit',UNIT,flush=True)
        result=d/'charge-census.json'
        command=[sys.executable,'-Bu',str(d/'census.py'),'--unit',str(UNIT),'--database',str(db),'--bindings',str(d/'bindings.json'),'--output',str(result)]
        outcome=subprocess.run(command,check=False,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        if result.is_file():
            census=json.loads(result.read_bytes())
            assert census['registered_db']==dbpin and census['unit']==UNIT and census['full_unit_acceptance'] is False
            evidence=d/'registered-charge-census.json.gz'
            document=dict(worker=worker,sample_task=SAMPLE_TASK,sample_sha256=sample_hash,archive=pin,census=census)
            evidence.write_bytes(gzip.compress(json.dumps(document,sort_keys=True,separators=(',',':')).encode(),mtime=0))
            assert task.upload_artifact('unit52-ci-state-charge-census',evidence,wait_on_upload=True)
        outcome.check_returncode()
        assert result.is_file() and census['component_counts_reconciled'] is True
        task.flush(wait_for_uploads=True)
    task.mark_completed()

if __name__=='__main__':
    run()
"""


def source():
    sample = json.loads((ROOT/'package-manifest.json').read_bytes())
    assert sample['script_sha256'] == SAMPLE_SCRIPT
    bound = (ROOT/'historical-runtime-source-bindings.json').read_bytes()
    assert digest(bound) == BINDINGS_SHA
    files = {}
    for key, raw in [('bindings.json', bound), ('census.py', (ROOT/'scan_ci_state_charges.py').read_bytes())]:
        blob = bytearray(gzip.compress(raw, compresslevel=9, mtime=0))
        blob[9] = 255  # Canonical gzip OS field across build platforms.
        assert gzip.decompress(blob) == raw
        files[key]=(digest(raw), base64.b64encode(blob).decode('ascii'))
    constants = dict(FILES=files, UNIT=UNIT, SAMPLE_TASK=SAMPLE, PLAN_SHA=sample['files']['validation-plan.json']['sha256'],
                     WITNESS_SHA=sample['files']['witness.tar.gz']['sha256'])
    program=''.join(k+'='+repr(v)+'\n' for k,v in constants.items())+textwrap.dedent(WORKER).lstrip()
    compile(program, 'ci-control-census-worker.py', 'exec')
    return program


def save_once(path, body):
    with NamedTemporaryFile(dir=path.parent) as f:
        f.write(body); f.flush(); os.fsync(f.fileno())
        try:
            os.link(f.name,path)
        except FileExistsError:
            assert path.read_bytes()==body


def idle_queue(queues, workers, now, pool_names=None, *, pool_hosts=None):
    hosts = ELIGIBLE_POOLS if pool_hosts is None else pool_hosts
    for queue_name, host in hosts.items():
        if pool_names is not None and queue_name not in pool_names:
            continue
        matches = [q for q in queues if q['name'] == queue_name]
        if not matches:
            continue
        queue, = matches
        if queue.get('entries'):
            continue
        allowed_listeners = {host+':gpu0,1,2,3', host+':gpu4,5,6,7'}
        if any(w['id'] not in allowed_listeners for w in workers
               if any(q['id'] == queue['id'] for q in w.get('queues', []))):
            continue
        busy=set()
        available=[]
        for worker in workers:
            if not worker['id'].startswith(host+':'):
                continue
            group=re.fullmatch(re.escape(host)+r':gpu([0-9]+(?:,[0-9]+)*)',worker['id'])
            if not group:
                if worker.get('task'):
                    busy.update(range(8))
                continue
            cards=set(map(int, group[1].split(',')))
            if worker.get('task'):
                busy.update(cards)
                continue
            age=(now-datetime.fromisoformat(worker['last_report_time'])).total_seconds()
            if (cards in ({0,1,2,3},{4,5,6,7}) and 0 <= age <= 120 and
                    any(q['id']==queue['id'] for q in worker.get('queues',[]))):
                available.append(cards)
        if available and all(not cards & busy for cards in available):
            return queue['id']
    return None


def enqueue_on_idle_four(client, tid, pool_names=None, *, pool_hosts=None):
    # All research controllers share this lock while selecting a physical group and enqueuing.
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        t, = client._api('tasks.get_all', {'id':[tid], 'only_fields':['id','status']})['tasks']
        assert t['id'] == tid
        if t['status'] != 'created':
            return None
        queues = client._api('queues.get_all', {'page_size':200})['queues']
        workers = client._api('workers.get_all', {})['workers']
        qid = idle_queue(queues, workers, datetime.now(timezone.utc), pool_names, pool_hosts=pool_hosts)
        if qid is None:
            return None
        assert client._api('tasks.enqueue', {'task':tid,'queue':qid})['queued'] == 1
        fresh, = client._api('tasks.get_all', {'id':[tid],'only_fields':['id','status','execution.queue']})['tasks']
        assert fresh['id'] == tid and fresh['execution']['queue'] == qid and fresh['status'] in ('queued','in_progress','completed')
        return qid


def advance(client, tid, program, parent):
    t=client.get_task(tid)
    assert t['script']['diff']==program and t['parent']==SAMPLE and t['project']==parent['project']
    if t['status']=='completed':
        artifact=metadata_for(t,'unit52-ci-state-charge-census')
        body=client.read_artifact(artifact)
        assert len(body)==artifact['content_size'] and digest(body)==artifact['hash']
        report=json.loads(gzip.decompress(body))
        sample_art=metadata_for(parent,'ci-reference-revision-samples')
        assert report['sample_task']==SAMPLE and report['sample_sha256']==sample_art['hash']
        row,=[r for r in json.loads((ROOT/'historical-runtime-source-bindings.json').read_bytes())['source_bound_units'] if r['unit']==UNIT]
        census=report['census']
        assert report['archive']==row['archive'] and census['registered_db']==row['registered_db']
        assert census['unit']==UNIT and census['events']==row['case']['events'] and census['bindings_sha256']==BINDINGS_SHA
        assert census['component_counts_reconciled'] is True and census['candidate_triggers_evaluated'] is False
        assert census['totals']['committed_state_charges']==census['totals']['reconstructed_state_charges']
        save_once(ROOT/'control52-registered-charge-census.json.gz',body)
        print('census read back',tid,digest(body),flush=True)
        return
    if t['status']!='created' or parent['status']!='completed':
        print('census', t['status'], 'sample',parent['status'],flush=True)
        return
    sample_art=metadata_for(parent,'ci-reference-revision-samples')
    raw=client.read_artifact(sample_art)
    assert digest(raw)==sample_art['hash'] and len(raw)==sample_art['content_size']
    sample=json.loads(raw)
    pins=json.loads((ROOT/'package-manifest.json').read_bytes())['files']
    assert sample['plan_sha256']==pins['validation-plan.json']['sha256'] and sample['witness_sha256']==pins['witness.tar.gz']['sha256']
    assert sample['scope']=='isolated event 000047 witnesses' and set(sample['reports'])=={'34','43'}
    assert all(r['all_nine_means_and_full_covariance_match_QR'] is True for r in sample['reports'].values())
    assert sample['full_unit_acceptance'] is False and sample['all81_consistency_proven'] is False
    qid=enqueue_on_idle_four(client,tid)
    if qid is None:
        print('waiting for an admitted idle four-card worker',flush=True)
        return
    print('census dispatched',tid,qid,flush=True)


def register_derived_task(client, parent, name, entry, program):
    pid = parent['id']
    existing = client._api('tasks.get_all', {
        'name': '^' + re.escape(name) + '$', 'project': [parent['project']], 'only_fields': ['id', 'name', 'status'],
    })['tasks']
    assert len(existing) <= 1
    tid = existing[0]['id'] if existing else client._api('tasks.clone', {
        'task': pid, 'new_task_parent': pid, 'new_task_name': name,
    })['id']
    def fresh():
        return client._api('tasks.get_by_id', {'task': tid})['task']
    task = fresh()
    assert tid != pid and task['id'] == tid and task['project'] == parent['project']
    assert task['parent'] == pid and task['name'] == name
    if task['script']['diff'] != program or task['script']['entry_point'] != entry:
        assert task['status'] == 'created' and task['script']['diff'] == parent['script']['diff']
        client._api('tasks.edit', {'task': tid, 'script': dict(parent['script'], diff=program, entry_point=entry)})
    verified = fresh()
    assert verified['script']['diff'] == program and verified['script']['entry_point'] == entry
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true',help='Register a draft without allocating a worker')
    modes.add_argument('--advance', action='store_true',help='Collect a result or release the draft after the sample and idle worker checks')
    args = parser.parse_args()
    program=source()
    pin=digest(program.encode())
    print('worker script SHA-256',pin)
    if not args.register and not args.advance:
        return
    client=ClearML()
    parent=client.get_task(SAMPLE)
    assert digest(parent['script']['diff'].encode()) in REGISTERED_SAMPLE_SCRIPTS
    if args.advance:
        record=json.loads((ROOT/'control52-census-task.json').read_bytes())
        assert record['parent']==SAMPLE and record['unit']==UNIT and record['script_sha256']==pin
        advance(client,record['task'],program,parent)
        return
    name='V2V CI revision historical unit52 retained state charge census '+pin[:12]
    entry='ci-control52-state-charge-census.py'
    verified=register_derived_task(client,parent,name,entry,program)
    tid=verified['id']
    rec=dict(task=tid,script_sha256=pin,parent=SAMPLE,unit=UNIT,name=name,scope='read-only historical state charge census')
    save_once(ROOT/'control52-census-task.json',encoded(rec))
    print('registered',tid,verified['status'])


if __name__=='__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main()

