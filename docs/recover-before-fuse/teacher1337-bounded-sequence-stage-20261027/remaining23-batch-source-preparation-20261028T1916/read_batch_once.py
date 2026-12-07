"""Candidate: one authorized rank source read; never execute teacher numerics.

Default --check-local is offline. Execution requires a separately recorded human
grant bound to this exact entry and contracts. One rank per invocation; failures
consume that rank's attempt, keep partial outputs, and never retry automatically.
"""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import importlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import urllib.parse

P = Path(__file__).resolve().parent
R = P.parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
INDEX = P/'source-contracts-and-current-registered-bindings.json'
INDEX_SHA = 'd80b7cef3b4a70472888b4e093602d355e30e8485dd8459a31813a5db091c9ec'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
ORDER = ('original_source_member_wire', 'stream_original_archive_selected_sequence_wire',
         'original_source_batch_member_wire', 'stream_original_archive_selected_batch_wire',
         'single_xz_original_wire_stream')
RESERVE = 120*1024**3
REMOTE = r'''
from pathlib import Path
import sys,json,hashlib,types,shutil,subprocess,time,os
assert not sys.flags.optimize
p=json.load(sys.stdin);c=p['contract'];root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher1337-remaining23-rank%d-source-once-20261028'%c['rank']
assert c['rank'] in (2,3,4,5,7) and sys.version_info[:2]==(3,12)
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
active=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
assert active <= {'rbf-teacher1337-seq0060-original-numeric-20261028'}, 'preserve active jobs; reassess resource admission'
mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert mem['MemAvailable']>8*1024**3 and free>8*1024**3+2*1024**2
assert p['inventory']['archive_bytes']==c['registered_archive_bytes']
assert p['inventory']['archive_sha256']==c['registered_archive_sha256']
for name in p['order']:
 entry=p['sources'][name]
 assert hashlib.sha256(entry['text'].encode()).hexdigest()==entry['sha256']
 m=types.ModuleType(name);sys.modules[name]=m;exec(compile(entry['text'],name+'.py','exec'),m.__dict__)
engine=sys.modules['stream_original_archive_selected_batch_wire']
_,_,selected=engine.inventory_contract(p['inventory'],c['sequences'])
assert selected==c['selected_members']
admission={'at':time.time(),'MemAvailable':mem['MemAvailable'],'disk_free_bytes':free,
 'active_containers':sorted(active),'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
 'no_new_resource_caps':True,'sender_payload_files_created':False,'numeric_execution':False}
if p['preflight_only']:
 print(json.dumps(admission));raise SystemExit(0)
root.mkdir()
(root/'resource-admission.json').write_text(json.dumps(admission,indent=2)+'\n')
for name,entry in p['sources'].items():(root/(name+'.py')).write_text(entry['text'])
(root/'source-contract.json').write_text(json.dumps(c,indent=2)+'\n')
code=1
try:
 def progress(v):print(json.dumps(dict(v,observed_at=time.time())),file=sys.stderr,flush=True)
 encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
 result=engine.read_original_http_archive_batch_to_wire(p['url'],p['headers_in_memory'],p['inventory'],c['sequences'],encoder,progress)
 progress({'phase':'single_XZ_finalized','proof':encoder.proof()})
 for name,entry in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==entry['sha256']
 code=0
except BaseException as e:
 print(json.dumps({'phase':'failure_preserved','error_type':type(e).__name__,'automatic_retry':False}),file=sys.stderr,flush=True)
finally:
 (root/'source-terminal.json').write_text(json.dumps({'at':time.time(),'exit_code':code,
  'credentials_persisted':False,'sender_payload_files_created':False,'numeric_execution':False,'automatic_retry':False})+'\n')
raise SystemExit(code)
'''


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def now():
    return datetime.datetime.now().astimezone().isoformat()


def bindings(rank):
    assert not sys.flags.optimize, 'assertion-based frozen contracts require normal Python'
    assert sha(INDEX) == INDEX_SHA
    idx = json.loads(INDEX.read_bytes())
    assert sha(idx['source_matrix']) == idx['source_matrix_sha256']
    assert sha(idx['existing_batch_component_qualification']) == idx['existing_batch_component_qualification_sha256']
    for path, expected in idx['source_code_pins'].items():
        assert sha(path) == expected
    row = next(b for b in idx['batches'] if b['rank'] == rank)
    assert sha(row['path']) == row['sha256']
    c = json.loads(Path(row['path']).read_bytes())
    assert c['rank'] == rank and c['source_task'] == TASK
    assert c['artifact_key'] == 'replay-rank%d' % rank
    assert c['sequences'] == row['sequences']
    assert sha(c['source_inventory']) == c['source_inventory_sha256']
    inv = json.loads(Path(c['source_inventory']).read_bytes())
    assert inv['archive_bytes'] == c['registered_archive_bytes'] == row['registered_archive_bytes']
    assert inv['archive_sha256'] == c['registered_archive_sha256']
    sys.path.insert(0, str(R))
    engine = importlib.import_module('stream_original_archive_selected_batch_wire')
    members, dirs, selected = engine.inventory_contract(inv, c['sequences'])
    assert selected == c['selected_members']
    assert len(members) == c['all_original_file_members_to_verify']
    assert len(dirs) == c['all_original_directory_members_to_verify']
    assert len(selected) == c['selected_member_count'] == 7*len(c['sequences'])
    assert sum(r['bytes'] for r in selected.values()) == c['selected_original_bytes'] == row['selected_original_bytes']
    sources = {n: {'text': (R/(n+'.py')).read_text(),
                   'sha256': idx['source_code_pins'][str(R/(n+'.py'))]} for n in ORDER}
    return c, inv, sources


def authorization(path, expected, rank, contract):
    assert path and expected and sha(path) == expected, 'explicit grant required'
    a = json.loads(Path(path).read_bytes())
    assert a['human_approved'] is True and a['scope'] == 'remaining23_original_source_read_only'
    assert a['entry_sha256'] == sha(__file__) and a['contracts_index_sha256'] == INDEX_SHA
    assert a['source_task'] == TASK and a['ssh_host'] == 'lbin@10.100.35.112'
    assert a['destination_root'] == str(BASE) and a['maximum_attempts_per_rank'] == 1
    assert a['numeric_execution_authorized'] is False
    assert a['ranks'][str(rank)]['sequences'] == contract['sequences']
    assert a['ranks'][str(rank)]['selected_original_bytes'] == contract['selected_original_bytes']
    assert a['ranks'][str(rank)]['contract_sha256'] == sha(P/('rank%d-source-contract.json' % rank))
    return a


def validated_url(url):
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
    assert not u.username and not u.password and not u.query and not u.fragment
    return urllib.parse.urlunsplit((u.scheme,'10.100.34.118:8081',u.path,'',''))


def run_locked(args):
    c, inv, sources = bindings(args.rank)
    authorization(args.authorization,args.authorization_sha256,args.rank,c)
    # The local guard spans admission, transfer, and registration readback.
    # Concurrent invocations fail without touching their remote source archives.
    with (P/'batch-transfer.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args,c,inv,sources)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rank', type=int, required=True, choices=(2,3,4,5,7))
    ap.add_argument('--check-local', action='store_true')
    ap.add_argument('--authorization')
    ap.add_argument('--authorization-sha256')
    args = ap.parse_args()
    c, inv, sources = bindings(args.rank)
    if args.check_local:
        print(json.dumps({'rank':args.rank,'sequences':c['sequences'],'selected_bytes':c['selected_original_bytes'],
                          'local_bindings_passed':True,'network_or_transfer_started':False}))
        return
    run_locked(args)


def execute(args,c,inv,sources):
    out = BASE/('teacher1337-remaining23-rank%d-source-once-20261028' % args.rank)
    assert not out.exists() and not any(q.is_symlink() for q in (out,*out.parents))
    assert shutil.disk_usage(out.parent).free > 2*c['selected_original_bytes']+RESERVE
    root = '/home/lbin/rbf-teacher1337-remaining23-rank%d-source-once-20261028' % args.rank
    payload = {'root':root,'contract':c,'inventory':inv,'sources':sources,'order':ORDER,'preflight_only':True}
    command = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)]
    admission = subprocess.run(command,input=json.dumps(payload),capture_output=True,text=True)
    assert admission.returncode == 0, 'remote admission failed; no transfer started'
    from clearml import Task
    from clearml.backend_api.session import Session
    task = Task.get_task(task_id=TASK);task.reload()
    artifact = task.artifacts[c['artifact_key']]
    assert str(task.status) == 'completed'
    assert artifact.size == c['registered_archive_bytes'] and artifact.hash == c['registered_archive_sha256']
    original_url = artifact.url
    url = validated_url(original_url)
    headers = Session().add_auth_headers({})
    assert headers and {k.lower() for k in headers} == {'authorization'}
    save(P/('rank%d-attempt-consumed.json' % args.rank), {'at':now(),'rank':args.rank,
         'authorization_sha256':args.authorization_sha256,'entry_sha256':sha(__file__),'automatic_retry':False})
    out.mkdir()
    save(out/'resource-admission.json', json.loads(admission.stdout))
    payload.update(preflight_only=False,url=url,headers_in_memory=headers)
    child = None
    try:
        wire = importlib.import_module('original_source_batch_member_wire')
        engine = importlib.import_module('stream_original_archive_selected_batch_wire')
        xz = importlib.import_module('single_xz_original_wire_stream')
        with (out/'progress-and-SSH-stderr.log').open('x') as log:
            child = subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
            save(out/'actual-start.json', {'at':now(),'PID':child.pid,'rank':args.rank,'numeric_execution':False})
            child.stdin.write(json.dumps(payload).encode());child.stdin.close()
            bound = c['selected_original_bytes']+(c['selected_member_count']+2)*16*1024
            decoder = xz.BoundedSingleXZReader(child.stdout,bound)
            result = wire.receive_original_batch_members(decoder,inv,c['sequences'],out/'original',RESERVE,engine.inventory_contract)
            outer = decoder.proof()
            code = child.wait()
        save(out/'actual-exit.json', {'at':now(),'actual_SSH_exit_code':code})
        assert code == 0, 'source failed; preserve, do not retry'
        task.reload();current = task.artifacts[c['artifact_key']]
        assert str(task.status) == 'completed' and current.url == original_url
        assert current.size == c['registered_archive_bytes'] and current.hash == c['registered_archive_sha256']
        assert result['whole_archive_proof']['complete_archive_sha256'] == c['registered_archive_sha256']
        save(out/'complete-source-readback.json', {'at':now(),'contract':c,'result':result,'outer_XZ':outer,
             'actual_SSH_exit_code':code,'registered_identity_before_and_after_passed':True,
             'numeric_execution':False,'teacher_target_accepted':False,'automatic_retry':False})
        print(json.dumps({'source_readback_complete':True,'rank':args.rank,'output':str(out),'numeric_execution':False}))
    except BaseException as error:
        # Close only this transfer's pipe; never signal or attach to experiment jobs.
        # This prevents a blocked writer after a receiver integrity/disk failure.
        if child is not None:
            child.stdout.close()
            if child.stdin and not child.stdin.closed:child.stdin.close()
            code = child.wait()
        else:
            code = None
        save(out/'failure-preserved.json', {'at':now(),'error_type':type(error).__name__,
             'actual_SSH_exit_code':code,'automatic_retry':False,'original_data_deleted':False})
        raise SystemExit('Source attempt failed and preserved; new authorization required')


if __name__ == '__main__':
    main()
