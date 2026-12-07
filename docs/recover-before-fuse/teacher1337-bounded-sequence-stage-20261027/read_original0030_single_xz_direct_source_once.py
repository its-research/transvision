"""First complete0030 source read: hash full original rank5; stream to external.

No numerical execution, source retry, task mutation or sender payload staging.
Authorization headers exist only in process memory and encrypted SSH stdin.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import urllib.parse
import original_source_member_wire as wire
import single_xz_original_wire_stream as xz
import stream_original_archive_selected_sequence_wire as engine

P = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
OUT = BASE/'teacher1337-rank5-sequence0030-direct-source-readback-20261028T0740'
ROOT = '/home/lbin/rbf-teacher1337-rank5-sequence0030-direct-wire-source-20261028T0740'
TASK = 'da292c8e4a084b689f8b1daedbc42cbd'
ARCHIVE_BYTES = 50298166260
ARCHIVE_SHA = '8802e2cdd64f6f990c45160379511b155c60f41eb59760669b6ee2c53c9f5a4b'
INVENTORY_SHA = '0b8c19c8927f66509e39c0b1bdb3e8aadd20b8988de9f03c91e5fdbbcc00f769'
PINS = {'single_xz_original_wire_stream': 'ca8e1e28efd22ee0a0e8d4e82c89fb2be700611a1bc8bc7b6df48ac67ddb7207',
        'original_source_member_wire': 'a9a580dcab46fb38da014e6274c8ee9f3aae39ed34d01471ed67e43ad3b1abbd',
        'stream_original_archive_selected_sequence_wire': 'df78358ee5308e837db24d558646230a0c2e28ab3a3eb0f2858aeb1611b328c5'}
REMOTE = r'''
from pathlib import Path
import sys,types,json,hashlib,shutil,subprocess,time,os
p=json.load(sys.stdin);root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-teacher1337-rank5-sequence0030-direct-wire-source-20261028T0740'
assert sys.version_info[:2]==(3,12)
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
active=set(subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines())
allowed={'rbf-teacher1337-seq0060-original-numeric-20261028',
         'rbf-teacher1337-seq0084-original-raw-numeric-20261028',
         'rbf-teacher1337-seq0077-original-raw-numeric-20261028'}
assert active<=allowed,'unknown active containers; preserve and reassess'
mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert mem['MemAvailable']>8*1024**3 and free>8*1024**3+2*1024**2
assert p['inventory']['archive_bytes']==50298166260
assert p['inventory']['archive_sha256']=='8802e2cdd64f6f990c45160379511b155c60f41eb59760669b6ee2c53c9f5a4b'
for name,entry in p['sources'].items():
 assert hashlib.sha256(entry['text'].encode()).hexdigest()==entry['sha256']
admission={'at':time.time(),'MemAvailable':mem['MemAvailable'],'disk_free_bytes':free,
 'existing_disk_reserve_bytes':8*1024**3,'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
 'active_containers':sorted(active),'new_CPU_RAM_affinity_BLAS_CUDA_caps':False,
 'selected_payload_files_to_materialize':0,'numeric_execution':False}
if p['preflight_only']:
 print(json.dumps(admission));raise SystemExit(0)
root.mkdir();(root/'source-resource-admission.json').write_text(json.dumps(admission,indent=2)+'\n')
for name in ('original_source_member_wire','stream_original_archive_selected_sequence_wire','single_xz_original_wire_stream'):
 entry=p['sources'][name]
 (root/(name+'.py')).write_text(entry['text'])
 m=types.ModuleType(name);sys.modules[name]=m;exec(compile(entry['text'],name+'.py','exec'),m.__dict__)
(root/'original-source-inventory.json').write_text(json.dumps(p['inventory'],indent=2)+'\n')
(root/'source-code-pins.json').write_text(json.dumps({n:v['sha256'] for n,v in p['sources'].items()},indent=2)+'\n')
exitcode=1
try:
 def progress(value):print(json.dumps(dict(value,observed_at=time.time())),file=sys.stderr,flush=True)
 encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
 result=sys.modules['stream_original_archive_selected_sequence_wire'].read_original_http_archive_to_wire(
     p['url'],p['headers_in_memory'],p['inventory'],'0030',encoder,progress)
 progress({'phase':'single_XZ_wire_finalized','proof':encoder.proof()})
 assert result['selected_payload_bytes']==7070559331
 for name,row in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==row['sha256']
 exitcode=0
except BaseException as error:
 print(json.dumps({'phase':'source_failure_preserved','error_type':type(error).__name__,
                   'automatic_retry':False}),file=sys.stderr,flush=True)
finally:
 (root/'source-supervisor-terminal.json').write_text(json.dumps({'at':time.time(),
  'observed_source_exit_code':exitcode,'sender_payload_files_created':False,
  'credentials_persisted':False,'numeric_execution':False,'automatic_retry':False},indent=2)+'\n')
raise SystemExit(exitcode)
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def bindings():
    sources = {}
    for name, expected in PINS.items():
        f = P/(name+'.py')
        assert sha(f) == expected
        sources[name] = {'text': f.read_text(), 'sha256': expected}
    q = json.loads((P/'direct-original-source-wire-local-and-Linux-external-control-qualification-20261028.json').read_bytes())
    assert q['archive_fixture_checks'] == 13 and q['wire_integrity_checks'] == 15
    assert q['actual_Linux_to_external_SSH_exit_code'] == 0
    assert q['independently_reread_selected7_original_SHA_passed']
    for row in q['source_code_pins']:
        assert sha(Path(row['path'])) == row['sha256']
    compressed = json.loads((P/'single-XZ-original-wire-local-Linux-control-qualification-20261028.json').read_bytes())
    assert compressed['local_integrity_checks']==38
    assert compressed['actual_Linux_to_external_SSH_exit_code']==0
    assert compressed['all7_original_full_SHA_independently_reread']
    assert compressed['single_XZ_CRC64_and_exact_EOF_passed']
    for row in compressed['source_pins']:
        assert sha(Path(row['path']))==row['sha256']
    index = BASE/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
    assert sha(index) == 'c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
    inv = P.parent/'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-5.json'
    assert sha(inv) == INVENTORY_SHA
    idx = json.loads(index.read_bytes())
    assert any(Path(r['path']).resolve() == inv.resolve() and r['sha256'] == INVENTORY_SHA for r in idx['source_pins'])
    inventory_raw = inv.read_bytes()
    assert hashlib.sha256(inventory_raw).hexdigest() == INVENTORY_SHA
    inventory = json.loads(inventory_raw)
    assert inventory['archive_bytes'] == ARCHIVE_BYTES and inventory['archive_sha256'] == ARCHIVE_SHA
    _, _, selected = engine.inventory_contract(inventory, '0030')
    assert len(selected) == 7 and sum(r['bytes'] for r in selected.values()) == 7070559331
    assert shutil.disk_usage(OUT.parent).free > 2*7070559331 + 120*1024**3
    return inventory, sources


def remote_preflight(inventory, sources):
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
        input=json.dumps({'root':ROOT,'inventory':inventory,'sources':sources,
                          'preflight_only':True}),capture_output=True,text=True)
    assert r.returncode == 0, 'Read-only resource admission failed; do not start source'
    return json.loads(r.stdout)


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    a = ap.parse_args()
    inventory, sources = bindings()
    admission = remote_preflight(inventory, sources)
    task = Task.get_task(task_id=TASK)
    task.reload()
    assert str(task.status) == 'completed'
    artifact = task.artifacts['replay-rank5']
    assert artifact.size == ARCHIVE_BYTES and artifact.hash == ARCHIVE_SHA
    before_url = artifact.url
    url = before_url.replace('10.100.35.118:8081','10.100.34.118:8081')
    u = urllib.parse.urlsplit(url)
    assert u.scheme == 'http' and u.netloc == '10.100.34.118:8081'
    assert not u.username and not u.password and not u.query and not u.fragment
    if a.preflight_only:
        print(json.dumps({'source_pins_passed':True,'resource_admission':admission,
             'registered_asset_size_SHA_current':True,'long_source_read_started':False,
             'sender_payload_files_created':False,'numeric_execution':False}))
        return
    assert not OUT.exists()
    claim = P/'original0030-direct-source-read-local-once.json'
    save(claim, {'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
         'source_task':TASK,'rank':5,'sequence':'0030','registered_bytes_before':ARCHIVE_BYTES,
         'registered_SHA_before':ARCHIVE_SHA,'source_pins':PINS,'remote_root':ROOT,
         'output':str(OUT),'source_retry':False,'numeric_execution':False})
    OUT.mkdir()
    save(OUT/'source-admission-before-read.json', admission)
    headers = Session().add_auth_headers({})
    assert headers and {k.lower() for k in headers} == {'authorization'}
    payload = {'root':ROOT,'inventory':inventory,'sources':sources,'preflight_only':False,
               'url':url,'headers_in_memory':headers}
    with (OUT/'source-progress-and-SSH-stderr.log').open('x') as log:
        child = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                 'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        save(OUT/'actual-SSH-source-started.json', {'at':datetime.datetime.now().astimezone().isoformat(),
             'PID':child.pid,'source_pins':PINS,'source_retry':False,'numeric_execution':False})
        child.stdin.write(json.dumps(payload).encode())
        child.stdin.close()
        decoder=xz.BoundedSingleXZReader(child.stdout,7070559331+64*1024)
        result = wire.receive_original_members(decoder,inventory,'0030',OUT/'original0030',
                                               120*1024**3,engine.inventory_contract)
        outer_proof=decoder.proof()
        code = child.wait()
    save(OUT/'actual-SSH-observed-exit.json', {'at':datetime.datetime.now().astimezone().isoformat(),
         'actual_exit_code':code,'automatic_retry':False,'sources_preserved':True})
    assert code == 0, 'Preserve source failure; no automatic retry'
    task.reload()
    current = task.artifacts['replay-rank5']
    assert str(task.status) == 'completed' and current.size == ARCHIVE_BYTES
    assert current.hash == ARCHIVE_SHA and current.url == before_url
    assert result['whole_archive_proof']['complete_archive_sha256'] == ARCHIVE_SHA
    receipt = {'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0030','rank':5,
         'source_task':TASK,'registered_archive_bytes_before_and_after':ARCHIVE_BYTES,
         'registered_archive_SHA_before_and_after':ARCHIVE_SHA,
         'complete_original_archive_stream_SHA_passed':True,
         'all42_original_file_member_SHA_passed':True,'all7_original_directory_members_checked':True,
         'all7_selected_files_external_full_SHA_readback':result['files'],
         'actual_SSH_transfer_exit_code':code,'actual_SSH_worker_exit_codes':[code],
         'sender_payload_files_created':False,'transport':'single_XZ6_CRC64_original_members_over_SSH_no_double_compression',
         'single_XZ_outer_proof':outer_proof,
         'input_source_bytes_ready_for_later_numeric_admission':True,
         'numeric_execution':False,'teacher_target_accepted':False,'source_deleted':False,
         'full46_accepted':False,'full_A_K_complete':False,'automatic_retry':False}
    save(OUT/'sequence0030-original-source-terminal-readback.json',receipt)
    print(json.dumps({'sequence0030_source_complete':True,'output':str(OUT),
                      'actual_SSH_exit_code':code,'numeric_execution':False}))


if __name__ == '__main__':
    main()
