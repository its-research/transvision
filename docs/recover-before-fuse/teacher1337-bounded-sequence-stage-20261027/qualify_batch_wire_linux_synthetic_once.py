"""One Linux/Mac synthetic batch transport control; no dataset/model export."""
from pathlib import Path
import base64
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import original_source_batch_member_wire as wire
import stream_original_archive_selected_batch_wire as engine
import single_xz_original_wire_stream as outer
from check_original_batch_source_wire import fixture, archive

P = Path(__file__).resolve().parent
OUT = P/'original-batch-wire-Linux-synthetic-control-20261028'
ROOT = '/home/lbin/rbf-original-batch-wire-synthetic-control-20261028'
NAMES = ('original_source_member_wire','stream_original_archive_selected_sequence_wire',
         'original_source_batch_member_wire','stream_original_archive_selected_batch_wire',
         'single_xz_original_wire_stream')
REMOTE = r'''
from pathlib import Path
import base64,hashlib,io,json,os,shutil,sys,time,types
p=json.load(sys.stdin);root=Path(p['root'])
assert str(root)=='/home/lbin/rbf-original-batch-wire-synthetic-control-20261028'
assert not root.exists() and not any(q.is_symlink() for q in (root,*root.parents))
assert sys.version_info[:2]==(3,12)
assert shutil.disk_usage(root.parent).free>8*1024**3+4*1024**2
raw=base64.b64decode(p['synthetic_archive_base64'],validate=True)
assert len(raw)<1024**2 and hashlib.sha256(raw).hexdigest()==p['inventory']['archive_sha256']
assert p['sequences']==['0001','0003']
assert p['inventory']['unpacked_file_bytes']<1024**2
assert set(p['sources'])==set(p['module_order'])
for name,row in p['sources'].items():
 assert hashlib.sha256(row['text'].encode()).hexdigest()==row['sha256']
root.mkdir()
admission={'at':time.time(),'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),
 'disk_free_bytes':shutil.disk_usage(root.parent).free,'synthetic_fixture_only':True,
 'dataset_or_model_bytes_exported':0,'new_CPU_RAM_affinity_BLAS_CUDA_limits':False,
 'GPU_used':False,'source_archive_materialized':False,'numeric_execution':False}
(root/'resource-observation.json').write_text(json.dumps(admission,indent=2)+'\n')
print(json.dumps(admission),file=sys.stderr,flush=True)
for name in p['module_order']:
 row=p['sources'][name];(root/(name+'.py')).write_text(row['text'])
 m=types.ModuleType(name);m.__file__=str(root/(name+'.py'));sys.modules[name]=m
 exec(compile(row['text'],m.__file__,'exec'),m.__dict__)
exitcode=1
try:
 encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
 proof=sys.modules['stream_original_archive_selected_batch_wire'].stream_members_to_wire(
  io.BytesIO(raw),p['inventory'],p['sequences'],encoder)
 outer_proof=encoder.proof()
 for name,row in p['sources'].items():
  assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest()==row['sha256']
 print(json.dumps({'synthetic_batch_sender_complete':True,'outer_proof':outer_proof,
  'all_source_fixture_members_SHA_passed':proof['all_original_file_members_SHA_passed'],
  'numeric_execution':False}),file=sys.stderr,flush=True)
 exitcode=0
finally:
 (root/'synthetic-control-terminal.json').write_text(json.dumps({'at':time.time(),
  'observed_source_exit_code':exitcode,'synthetic_fixture_only':True,
  'dataset_or_model_bytes_exported':0,'numeric_execution':False,
  'automatic_retry':False},indent=2)+'\n')
raise SystemExit(exitcode)
'''


def h(raw):return hashlib.sha256(raw).hexdigest()


def save(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')


def main():
    control=P/'original-batch-source-wire-local-control-20261028/local-controls-terminal.json'
    qualified=json.loads(control.read_bytes())
    assert qualified['checks_passed']==30 and not qualified['numeric_execution']
    for path,pin in qualified['source_code_pins'].items():
        assert h(Path(path).read_bytes())==pin
    sources={name:{'text':(P/(name+'.py')).read_text(),
                   'sha256':h((P/(name+'.py')).read_bytes())} for name in NAMES}
    generated=fixture()
    for sid in ('0001','0003'):
        generated[f'rank-9/{sid}/sequence-0.sqlite']=hashlib.shake_256(
            ('synthetic-transport-control-only-'+sid).encode()).digest(128*1024)
    raw,inventory=archive(generated)
    assert len(raw)<1024**2 and inventory['unpacked_file_bytes']<1024**2
    assert not OUT.exists()
    claim=P/'original-batch-wire-Linux-synthetic-control-once.json'
    save(claim,{'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
        'output':str(OUT),'entry_sha256':h(Path(__file__).read_bytes()),
        'synthetic_fixture_only':True,'dataset_or_model_bytes_exported':0,
        'numeric_execution':False,'automatic_retry':False})
    OUT.mkdir()
    payload={'root':ROOT,'sources':sources,'module_order':list(NAMES),
        'synthetic_archive_base64':base64.b64encode(raw).decode(),
        'inventory':inventory,'sequences':['0001','0003']}
    save(OUT/'synthetic-inventory.json',inventory)
    with (OUT/'SSH-synthetic-control-stderr.log').open('x') as log:
        child=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
            'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        save(OUT/'actual-SSH-started.json',{'PID':child.pid,'synthetic_fixture_only':True,
            'dataset_or_model_bytes_exported':0,'numeric_execution':False})
        child.stdin.write(json.dumps(payload).encode());child.stdin.close()
        selected=sum(row['bytes'] for row in inventory['files'] if row['name'].split('/')[1] in payload['sequences'])
        decoder=outer.BoundedSingleXZReader(child.stdout,selected+16*wire.MAX_HEADER)
        result=wire.receive_original_batch_members(decoder,inventory,payload['sequences'],
            OUT/'selected14-fixture-files',0,engine.inventory_contract)
        outer_proof=decoder.proof()
        code=child.wait()
    save(OUT/'actual-SSH-observed-exit.json',{'observed_exit_code':code,
        'automatic_retry':False,'numeric_execution':False})
    assert code==0,'Preserve failure; no automatic retry'
    for row in result['files']:
        assert Path(row['path']).read_bytes()==generated[row['archive_member']]
    messages=[json.loads(line) for line in (OUT/'SSH-synthetic-control-stderr.log').read_text().splitlines()]
    sender=next(row for row in messages if row.get('synthetic_batch_sender_complete'))
    assert sender['outer_proof']==outer_proof and sender['all_source_fixture_members_SHA_passed']==28
    for path,pin in qualified['source_code_pins'].items():assert h(Path(path).read_bytes())==pin
    save(OUT/'Linux-synthetic-control-terminal-readback.json', {
        'at':datetime.datetime.now().astimezone().isoformat(),'synthetic_fixture_only':True,
        'actual_Linux_to_Mac_SSH_exit_code':code,'all14_fixture_files_byte_exact':True,
        'single_XZ_CRC64_prefix_SHA_exact_EOF_passed':True,'outer_proof':outer_proof,
        'source_code_pins':{str(P/(n+'.py')):row['sha256'] for n,row in sources.items()},
        'local30_integrity_controls_sha256':h(control.read_bytes()),
        'Linux_synthetic_batch_wire_qualified':True,'real_registered_archive_qualified':False,
        'dataset_or_model_bytes_exported':0,'new_CPU_RAM_affinity_BLAS_CUDA_limits':False,
        'GPU_used':False,'numeric_execution':False,'production_deployed':False,
        'teacher_modified':False,'automatic_retry':False,'full_A_K_complete':False})
    print(json.dumps({'actual_SSH_exit_code':code,'all14_generated_fixture_files_exact':True,
        'output':str(OUT),'dataset_or_model_bytes_exported':0,'production_deployed':False}))


if __name__=='__main__':main()
