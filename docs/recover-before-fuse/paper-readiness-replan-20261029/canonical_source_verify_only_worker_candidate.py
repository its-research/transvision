"""Linux-only candidate worker; no CLI download without a new bound source grant.

Input contains small pinned sources/inventory and ephemeral HTTP headers. Only
metadata/receipts are written; archive/member payload remains bounded in memory.
The caller must recheck live ClearML registration before AND after this worker.
"""
from pathlib import Path
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import types
import urllib.parse

TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
GROUPS = {1:['0022','0035','0050','0068','0082'],3:['0004','0025','0072'],
          4:['0005','0040','0056','0093'],5:['0008','0041','0094'],7:['0033','0062']}
PINS = {
 'original_source_member_wire':'a9a580dcab46fb38da014e6274c8ee9f3aae39ed34d01471ed67e43ad3b1abbd',
 'stream_original_archive_selected_sequence_wire':'df78358ee5308e837db24d558646230a0c2e28ab3a3eb0f2858aeb1611b328c5',
 'original_source_batch_member_wire':'cc8a5c862342b7ba9cbd102131b49129d1f4a8969498a924529d854a076a869d',
 'stream_original_archive_selected_batch_wire':'cf2b22ecba5f5dbbebcebc9c85f9ac0af6b45864957b78f1e720c2b1c0f13a8d',
 'canonical_source_verify_only_wire':'119bf85a434f2decd4e5417359e614309a76d1be10813f003a28e3ea7d85e1d6'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def validate_job(p):
    assert platform.system() == 'Linux' and not sys.flags.optimize
    assert sys.version_info[:2] == (3,12)
    assert p['source_task'] == TASK
    rank=p['row']['rank'];assert type(rank) is int and rank in GROUPS
    row=p['row'];assert row['sequences']==GROUPS[rank]
    root=Path(p['root'])
    assert str(root)=='/home/lbin/rbf-teacher1337-canonical-source-verify-only-rank%d-first-20261101'%rank
    assert not root.exists() and not any(x.is_symlink() for x in (root,*root.parents))
    assert set(p['sources'])==set(PINS)
    for name,pin in PINS.items():
        raw=p['sources'][name].encode();assert len(raw)<1024**2 and digest(raw)==pin
    inventory_raw=p['inventory_text'].encode()
    assert len(inventory_raw)<8*1024**2 and digest(inventory_raw)==row['inventory_SHA256']
    inv=json.loads(inventory_raw);reg=row['registered_artifact']
    assert reg['artifact']=='replay-rank%d'%rank
    assert inv['archive_bytes']==reg['bytes'] and inv['archive_sha256']==reg['sha256']
    before=p['registration_before']
    assert before['source_task']==TASK and before['status']=='completed'
    assert before['artifact']==reg['artifact'] and before['bytes']==reg['bytes'] and before['sha256']==reg['sha256']
    observed=datetime.datetime.fromisoformat(before['observed_at'])
    assert observed.tzinfo is not None
    age=(datetime.datetime.now(datetime.timezone.utc)-observed).total_seconds()
    assert -10 <= age <= 120,'Fresh current registration required'
    url=urllib.parse.urlsplit(p['url'])
    assert url.scheme=='http' and url.hostname=='10.100.34.118' and url.port==8081
    assert not url.username and not url.password and not url.query and not url.fragment
    assert url.path.startswith('/') and before['url']==p['url']
    headers=p['headers_in_memory']
    assert type(headers) is dict and {k.lower() for k in headers}=={'authorization'}
    assert all(type(v) is str and v and '\n' not in v and '\r' not in v for v in headers.values())
    grant_raw=p['authorization_text'].encode();grant=json.loads(grant_raw)
    assert digest(grant_raw)==p['authorization_SHA256']
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope']=='teacher1337_future17_canonical_source_verify_only_once_per_rank'
    assert grant['source_task']==TASK and grant['ranks']==[1,3,4,5,7]
    assert grant['execution_count_per_rank']==1 and grant['automatic_retry'] is False
    assert grant['source_GET_only_on112'] is True and grant['payload_storage_allowed'] is False
    assert grant['numeric_execution_allowed'] is False
    assert grant['worker_SHA256']==digest(Path(__file__).read_bytes())
    assert grant['rows']==p['all_rows'] and row in grant['rows']
    assert [r['rank'] for r in grant['rows']]==[1,3,4,5,7]
    return root,inv


def load_pinned_sources(p):
    for name,pin in PINS.items():
        raw=p['sources'][name].encode();assert digest(raw)==pin
        module=types.ModuleType(name);sys.modules[name]=module
        exec(compile(raw,name+'.py','exec'),module.__dict__)
    engine=sys.modules['stream_original_archive_selected_batch_wire']
    inv=json.loads(p['inventory_text']);row=p['row']
    members,dirs,selected=engine.inventory_contract(inv,row['sequences'])
    assert selected==row['selected_members']
    assert len(members)==row['full_archive_file_members'] and len(dirs)==row['full_archive_directory_members']
    assert len(selected)==7*len(row['sequences'])
    assert sum(v['bytes'] for v in selected.values())==row['selected_bytes']
    return engine,sys.modules['canonical_source_verify_only_wire']


def resource_admission(root):
    active=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
    assert not active,'Preserve current numeric jobs; wait for an idle interval'
    mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
    free=shutil.disk_usage(root.parent).free
    assert mem['MemAvailable']>8*1024**3 and free>8*1024**3+2*1024**2
    return dict(at=datetime.datetime.now().astimezone().isoformat(),MemAvailable=mem['MemAvailable'],disk_free_bytes=free,
                active_containers=active,CPU_affinity_observed=sorted(os.sched_getaffinity(0)),no_new_resource_caps=True)


def save(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def execute(p):
    root,inv=validate_job(p)
    engine,receiver=load_pinned_sources(p)
    admission=resource_admission(root)
    root.mkdir()  # Exclusive once guard, retained on any failure; never erase/retry.
    save(root/'admission.json',admission)
    save(root/'attempt-consumed.json',dict(rank=p['row']['rank'],authorization_SHA256=p['authorization_SHA256'],
         worker_SHA256=digest(Path(__file__).read_bytes()),automatic_retry=False))
    start=time.monotonic();wall=datetime.datetime.now().astimezone().isoformat()
    save(root/'actual-source-start.json',dict(at=wall,phase='registered_archive_source_SHA_stream',numeric_execution=False))
    try:
        def progress(v):
            with (root/'progress.jsonl').open('a') as f:
                f.write(json.dumps(dict(v,observed_at=datetime.datetime.now().astimezone().isoformat()))+'\n')
        proof=receiver.verify_http_archive(p['url'],p['headers_in_memory'],inv,p['row']['sequences'],engine,progress)
        result=dict(source_task=TASK,rank=p['row']['rank'],started_at=wall,
             finished_at=datetime.datetime.now().astimezone().isoformat(),wall_seconds=time.monotonic()-start,
             proof=proof,registration_before=p['registration_before'],registration_after_still_required=True,
             caller_saved_receipt_SHA_readback_still_required=True,source_protocol_final_join_still_required=True,
             no_payload_files_created=True,Mac_payload_currentness_verified=False,numeric_execution=False,
             full_scoped_acceptance=False,automatic_retry=False)
        save(root/'stream-complete.json',result)
        raw=(root/'stream-complete.json').read_bytes()
        return dict(result=result,receipt_bytes=len(raw),receipt_SHA256=digest(raw),computed_on112=True)
    except BaseException as exc:
        save(root/'failure-preserved.json',dict(error_type=type(exc).__name__,
             wall_seconds=time.monotonic()-start,source_attempt_consumed=True,automatic_retry=False,
             credentials_or_exception_text_saved=False))
        raise SystemExit('Source verification failed; preserved; no automatic retry') from None


if __name__=='__main__':
    job=json.load(sys.stdin)
    print(json.dumps(execute(job)))
