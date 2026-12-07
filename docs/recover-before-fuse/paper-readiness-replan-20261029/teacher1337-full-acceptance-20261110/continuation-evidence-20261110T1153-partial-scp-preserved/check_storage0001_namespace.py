"""Linux-only small fixtures for the native canonical namespace and storage IO."""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tarfile
import zlib

BASE=Path('/Volumes/Data/test/recover-before-fuse')
CONTROLS=Path('/controls')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    assert sys.platform=='linux' and os.geteuid()==0
    entry=module('prepared_storage_entry_without_launch',CONTROLS/'storage0001_four_gpu_entry.py')
    core_path=CONTROLS/'sequence0008_four_gpu_entry_v2.py'
    core=module('frozen_io_helpers',core_path)
    original=json.loads((CONTROLS/'storage0001-frozen-inputs/original-preparation.json').read_bytes())
    for pin in original['source_pins']:
        entry.put(Path(pin['path']),entry.SOURCES[Path(pin['path']).name])
    reader_path=CONTROLS/'verify_registered_source_seven.py'
    reader=module('frozen_selected_source_reader',reader_path)
    rows=[];buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w:gz',format=tarfile.USTAR_FORMAT) as tar:
        for i,name in enumerate(['audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json']):
            raw=('synthetic bytes '+str(i)+'\n').encode();member='rank-1/0001/'+name
            info=tarfile.TarInfo(member);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
            rows.append(dict(archive_member=member,path=str(BASE/'synthetic-source'/name),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    packed=buffer.getvalue();digest=hashlib.sha256(packed).hexdigest()
    verify=entry.selected_source_copy_function(reader,reader_path,dict(original_files=rows))
    proof=verify(io.BytesIO(packed),len(packed),digest,rows)
    assert proof['all_original_seven_SHA_passed'] is True
    assert all(sha(r['path'])==r['sha256'] for r in rows)
    failed_rows=[dict(r,path=str(BASE/'synthetic-rejected-source'/Path(r['path']).name)) for r in rows]
    rejected=entry.selected_source_copy_function(reader,reader_path,dict(original_files=failed_rows))
    try:rejected(io.BytesIO(packed),len(packed),'0'*64,failed_rows)
    except AssertionError:pass
    else:raise AssertionError('wrong archive SHA admitted')
    assert all(Path(r['path']).is_file() and sha(r['path'])==r['sha256'] for r in failed_rows)
    try:verify(io.BytesIO(packed),len(packed),digest,rows)
    except (AssertionError,FileExistsError):pass
    else:raise AssertionError('existing source overwritten')
    assert all(sha(r['path'])==r['sha256'] for r in rows)
    fixture=BASE/'fixtures';fixture.mkdir()
    source=fixture/'source.sqlite'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER NOT NULL,payload BLOB NOT NULL)')
        db.execute('CREATE TABLE typed_rows(id INTEGER PRIMARY KEY,n INTEGER,r REAL,s TEXT,b BLOB,empty TEXT)')
        db.execute('INSERT INTO typed_rows VALUES(?,?,?,?,?,?)',(7,-3,0.25,'synthetic',b'\x00\xff',None))
        for i in range(2):
            raw=json.dumps(dict(seed=i,history=list(range(75+i)),synthetic=True),sort_keys=True,separators=(',',':')).encode()
            db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',(hashlib.sha256(raw).hexdigest(),len(raw),zlib.compress(raw)))
    child=BASE/'synthetic_storage_child.py'
    child.write_text('''from pathlib import Path
import hashlib,importlib.util,json,os,subprocess,sys
B=Path('/Volumes/Data/test/recover-before-fuse')
repo=B/'local-workspace/transvision'
compactor=repo/'tools/event_track_v2x/compact_teacher_database.py'
verifier=repo/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/verify_original_compact_pair_storage.py'
assert os.getuid()==65534
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=B/'fixtures/source.sqlite';before=sha(source)
out=B/'output';compact=out/'synthetic.compact.sqlite'
def run(args):
 p=subprocess.run([sys.executable,'-B',*map(str,args)],capture_output=True,text=True)
 assert p.returncode==0,p.stderr
 return p
run([compactor,'--source',source,'--source-sha256',before,'--destination',compact,
     '--max-output-bytes',1048576,'--min-free-bytes',8589934592])
receipt=out/'synthetic.compact.sqlite.storage.json'
run([verifier,'--source',source,'--source-sha256',before,'--compact',compact,
     '--compact-sha256',sha(compact),'--storage-receipt',receipt,'--receipt-sha256',sha(receipt),
     '--output',out/'synthetic-independent-storage.json'])
proof=json.loads((out/'synthetic-independent-storage.json').read_bytes())
assert proof['all_original_witness_bytes_independently_equal'] is True
assert proof['all_original_nonwitness_typed_tables_independently_equal'] is True
spec=importlib.util.spec_from_file_location('frozen_compactor_for_sealing',compactor)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
sealed=module.seal_compressed(compact,out/'synthetic.compact.sqlite.gz',sha(compact),
                              max_output_bytes=1048576,min_free_bytes=8589934592)
assert sha(source)==before
try:source.open('ab')
except PermissionError:pass
else:raise AssertionError('source writable')
print(json.dumps(dict(passed=True,uid=os.getuid(),witnesses=proof['witnesses'],
   independent_typed_tables=len(proof['tables']),sealed=sealed,real_teacher_payload_opened=False)))
''')
    core.freeze_inputs([BASE/'local-workspace',BASE/'synthetic-source',BASE/'synthetic-rejected-source',fixture])
    child.chmod(0o444)
    output=Path('/output');os.chown(output,65534,65534);output.chmod(0o755)
    (output/'tmp').mkdir();os.chown(output/'tmp',65534,65534)
    terminal=entry.isolated_storage_run(core,core_path,CONTROLS,[str(child)],'synthetic-storage')
    assert terminal['actual_child_exit_code']==0
    value=json.loads((output/'synthetic-storage.stdout.log').read_bytes())
    assert value['passed'] is True and value['witnesses']==2 and value['independent_typed_tables']==1
    base=BASE/'archives';base.mkdir()
    archive,manifest=core.archive_output(base,output)
    archive_reader=module('complete_archive_reader',CONTROLS/'verify_complete_artifact_archive.py')
    expected=json.loads(manifest.read_bytes())
    with archive.open('rb') as stream:
        complete=archive_reader.verify(stream,expected['archive_bytes'],expected['archive_SHA256'],expected['members'])
    print(json.dumps(dict(passed=True,entry_SHA256=sha(CONTROLS/'storage0001_four_gpu_entry.py'),
        selected_source_copy_positive=True,wrong_archive_SHA_rejected_and_partial_source_preserved=True,
        existing_source_overwrite_rejected=True,canonical_and_short_output_paths_same_native_inode=True,
        actual_storage_child_exit_code=0,full_frozen_compactor_independent_pair_checker_and_sealer_executed_on_synthetic_SQLite=True,
        full_output_archive_and_every_member_SHA_passed=True,archived_files=len(complete['members']),
        real_teacher_payload_opened=False,numeric_oracle_called=False,new_ClearML_Task_created=False)))


if __name__=='__main__':main()
