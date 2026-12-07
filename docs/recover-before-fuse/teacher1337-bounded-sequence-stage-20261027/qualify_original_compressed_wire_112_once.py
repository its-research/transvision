"""One live Linux-to-external 32MiB wire control; no model or archive retry."""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import original_source_member_wire as wire
from single_xz_original_wire_stream import BoundedSingleXZReader
import stream_original_archive_selected_sequence_wire as source

P = Path(__file__).resolve().parent
OUT = P/'original-compressed-wire-112-external-control-20261028'
PINS = {'original_source_member_wire': 'a9a580dcab46fb38da014e6274c8ee9f3aae39ed34d01471ed67e43ad3b1abbd',
        'stream_original_archive_selected_sequence_wire': 'df78358ee5308e837db24d558646230a0c2e28ab3a3eb0f2858aeb1611b328c5',
        'single_xz_original_wire_stream': 'ca8e1e28efd22ee0a0e8d4e82c89fb2be700611a1bc8bc7b6df48ac67ddb7207'}
SAMPLE_SHA = '3c69244e187ffa539e061c07dde09dc039b570e6f37c80cdcbcf36d8fe95124a'
REMOTE = r'''
from pathlib import Path
import sys,types,json,hashlib,io,gzip,tarfile
p=json.load(sys.stdin)
for name in ('original_source_member_wire','stream_original_archive_selected_sequence_wire','single_xz_original_wire_stream'):
 entry=p['sources'][name];assert hashlib.sha256(entry['text'].encode()).hexdigest()==entry['sha256']
 m=types.ModuleType(name);sys.modules[name]=m;exec(compile(entry['text'],name+'.py','exec'),m.__dict__)
wire=sys.modules['original_source_member_wire'];engine=sys.modules['stream_original_archive_selected_sequence_wire']
f=Path('/home/lbin/rbf-teacher1337-rank2-sequence0084-source-stream-20261028T0225/selected0084/sequence-0.sqlite')
def identity():
 s=f.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
before=identity();assert before[2]==2364956672
parts=[]
with f.open('rb') as stream:
 for offset in (0,591237120,1182478336,1773715456):
  stream.seek(offset);parts.append(stream.read(8*1024**2))
sample=b''.join(parts);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha(sample)==p['sample_sha256']
names=('audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json')
sids=('0008','0030','0041','0057','0087','0094')
values={f'rank-3/{s}/{n}':(s+':'+n+'\n').encode() for s in sids for n in names}
values['rank-3/0087/sequence-0.sqlite']=sample
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w',format=tarfile.USTAR_FORMAT) as t:
 for name in ['rank-3']+['rank-3/'+s for s in sids]:
  item=tarfile.TarInfo(name);item.type=tarfile.DIRTYPE;t.addfile(item)
 for name,raw in values.items():
  item=tarfile.TarInfo(name);item.size=len(raw);t.addfile(item,io.BytesIO(raw))
archive=gzip.compress(buf.getvalue(),mtime=0)
inventory={'archive_bytes':len(archive),'archive_sha256':sha(archive),'members':49,
 'unpacked_file_bytes':sum(map(len,values.values())),
 'files':[{'name':n,'bytes':len(v),'sha256':sha(v)} for n,v in values.items()]}
descriptor={'type':'fixed_control_inventory','inventory':inventory,
 'source_pins':{n:v['sha256'] for n,v in p['sources'].items()},'sample_sha256':sha(sample)}
sys.stdout.buffer.write(wire._header(descriptor));sys.stdout.buffer.flush()
encoder=sys.modules['single_xz_original_wire_stream'].SingleXZWriter(sys.stdout.buffer)
engine.stream_members_to_wire(io.BytesIO(archive),inventory,'0087',encoder)
assert encoder.finished
assert before==identity(),'original SQLite changed during read-only control'
'''


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def main():
    sources = {}
    for name, expected in PINS.items():
        raw = (P/(name+'.py')).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        sources[name] = {'text': raw.decode(), 'sha256': expected}
    spec = importlib.util.spec_from_file_location('fixed_wire_source_values', P/'check_original_direct_wire_source_fixtures.py')
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    expected_members = {n: {'name': n, 'bytes': len(v), 'sha256': hashlib.sha256(v).hexdigest()}
                        for n, v in fixture.files.items()}
    name = 'rank-3/0087/sequence-0.sqlite'
    expected_members[name] = {'name': name, 'bytes': 32*1024**2, 'sha256': SAMPLE_SHA}
    assert not OUT.exists()
    OUT.mkdir()
    save(OUT/'once-claim.json', {'at': datetime.datetime.now().astimezone().isoformat(),
         'PID': os.getpid(), 'source_pins': PINS, 'numeric_execution': False,
         'scope': 'fixed control archive with original32MiB SQLite ranges only'})
    with (OUT/'SSH-stderr.log').open('x') as log:
        child = subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
                 'lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        save(OUT/'actual-child-started.json', {'PID': child.pid, 'source_pins': PINS})
        child.stdin.write(json.dumps({'sources': sources, 'sample_sha256': SAMPLE_SHA}).encode())
        child.stdin.close()
        line = child.stdout.readline(wire.MAX_HEADER+1)
        assert line.endswith(b'\n') and len(line) <= wire.MAX_HEADER
        descriptor = json.loads(line)
        assert descriptor['type'] == 'fixed_control_inventory'
        assert descriptor['source_pins'] == PINS and descriptor['sample_sha256'] == SAMPLE_SHA
        inventory = descriptor['inventory']
        assert len(inventory['files']) == len(expected_members) == 42
        assert {r['name']: r for r in inventory['files']} == expected_members
        assert inventory['members'] == 49
        save(OUT/'fixed-control-source-descriptor.json', descriptor)
        decoder = BoundedSingleXZReader(child.stdout,33554543+64*1024)
        result = wire.receive_original_members(decoder, inventory, '0087', OUT/'original7',
                                               120*1024**3, source.inventory_contract)
        encoding_proof = decoder.proof()
        save(OUT/'single-XZ-wire-full-end-to-end-proof.json',encoding_proof)
        code = child.wait()
    save(OUT/'actual-SSH-observed-exit.json', {'actual_exit_code': code,
         'original_source_not_deleted': True, 'automatic_retry': False})
    assert code == 0, 'Preserve failed control; do not retry'
    assert result['all7_original_member_SHA_reread'] and result['payload_bytes'] == 33554543
    save(OUT/'terminal-control-qualification.json', {
        'at': datetime.datetime.now().astimezone().isoformat(), 'source_pins': PINS,
        'actual_SSH_exit_code': code, 'selected7_full_SHA_reread': True,
        'payload_bytes': result['payload_bytes'], 'sender_payload_files_created': False,
        'single_XZ_full_stream_proof': encoding_proof,
        'sample_sha256': SAMPLE_SHA, 'new_CPU_RAM_affinity_BLAS_limits': False,
        'real_full_sequence_or_registered_archive_qualified': False,
        'numeric_execution': False, 'teacher_modified': False, 'source_deleted': False})
    print(json.dumps({'live_control_passed': True, 'output': str(OUT),
                      'actual_SSH_exit_code': code, 'numeric_execution': False}))


if __name__ == '__main__':
    main()
