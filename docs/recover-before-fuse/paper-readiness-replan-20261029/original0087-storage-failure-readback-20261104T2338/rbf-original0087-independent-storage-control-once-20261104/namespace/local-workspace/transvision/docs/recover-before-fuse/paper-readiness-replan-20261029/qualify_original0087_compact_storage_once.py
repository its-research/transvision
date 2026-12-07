"""UNQUALIFIED Linux storage-only entry; requires a new explicit once grant.

No target/state/model oracle, real worker/pool or experiment dispatch. Original
311,898,112-byte database remains read-only. All partial outputs are retained.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
import zlib

BASE=Path('/Volumes/Data/test/recover-before-fuse')
CONTROL=BASE/'storage-control'
PROJECT=Path(__file__).absolute().parent.parents[2]
TOOLS=PROJECT/'tools/event_track_v2x'
SOURCE=CONTROL/'raw/sequence-0.sqlite'
SOURCE_SHA='64a24631d844df9cdc192328f37a0625894be405455d053a1c5bec6c2b9c8eeb'
SOURCE_BYTES=311898112
MAX_OUTPUT_BYTES=623796224
RESERVE=8*1024**3
CONTROL_OVERHEAD=32*1024**2
WRITER_SHA='fce8ef35bfb2cfa9f1e1aacf25ff01d47722c04c4dca2bc4aeb7f4603360422a'
CODEC_SHA='a7e8a12ccd5bc1e063b9c7c6e1262a525a9783fa377bbd81448ecfe148551895'
READER_SHA='99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
TABLE_SHA='ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()


def ordinary(path):
    p=Path(path).absolute()
    if not p.is_file() or any(x.is_symlink() for x in (p,*p.parents)):
        raise ValueError('ordinary existing file required')
    return p


def write(path,value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def identity(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def resource_observation():
    mem={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()}
    return {'at':datetime.datetime.now().astimezone().isoformat(),
            'free_disk_bytes':shutil.disk_usage(CONTROL/'output').free,
            'MemAvailable_bytes':mem['MemAvailable'],
            'CPU_cgroup_observed':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
            'RAM_cgroup_observed':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
            'new_CPU_RAM_thread_affinity_or_GPU_limits_added':False}


def check_sources():
    paths={
        'writer':TOOLS/'compact_teacher_database.py',
        'codec':PROJECT/'transvision/models/event_track_v2x/compact_witness_storage.py',
        'reader':TOOLS/'compact_teacher_reader.py',
        'table_verifier':TOOLS/'verify_compact_teacher_collection.py',
        'independent_checker':Path(__file__).with_name('verify_original_compact_pair_storage_current_reader.py'),
        'entry':Path(__file__),
    }
    declared=json.loads(ordinary(CONTROL/'source-pins.json').read_bytes())
    if set(declared['files'])!=set(paths):raise ValueError('complete six-source binding required')
    for key,path in paths.items():
        pin=declared['files'][key];p=ordinary(path)
        if p.stat().st_size!=pin['bytes'] or sha(p)!=pin['sha256']:
            raise ValueError('source SHA mismatch: '+key)
    for key,digest in [('writer',WRITER_SHA),('codec',CODEC_SHA),('reader',READER_SHA),('table_verifier',TABLE_SHA)]:
        if sha(paths[key])!=digest:raise ValueError('original frozen source changed: '+key)
    return paths,declared


def independent_check(checker,source,compact,receipt,folder,expected_success):
    folder.mkdir(exist_ok=False)
    output=folder/'independent-storage.json'
    command=[sys.executable,'-B',str(checker),'--source',str(source),
        '--compact',str(compact),'--storage-receipt',str(receipt),'--output',str(output),
        '--source-sha256',sha(source),'--compact-sha256',sha(compact),
        '--receipt-sha256',sha(receipt)]
    started=time.monotonic();result=subprocess.run(command,capture_output=True,text=True)
    (folder/'stdout.log').write_text(result.stdout);(folder/'stderr.log').write_text(result.stderr)
    report={'actual_exit_code':result.returncode,'expected_success':expected_success,
            'wall_seconds':time.monotonic()-started,'automatic_retry':False}
    write(folder/'process-terminal.json',report)
    if (result.returncode==0)!=expected_success:
        raise ValueError('independent storage control outcome differs: '+folder.name)
    if expected_success:
        proof=json.loads(output.read_bytes())
        for key in ('all_original_witness_bytes_independently_equal',
                    'all_original_nonwitness_typed_tables_independently_equal',
                    'schema_and_witness_key_order_preserved','source_and_compact_files_preserved'):
            if proof.get(key) is not True:raise ValueError('incomplete independent storage coverage')
        if proof['producer_codec_imported'] is not False or proof['numeric_oracles_called'] is not False:
            raise ValueError('independent storage-only boundary violated')
        return proof
    if output.exists():raise ValueError('rejected synthetic input produced success proof')


def synthetic_controls(writer,checker,out):
    root=out/'synthetic';root.mkdir()
    source=root/'original.sqlite';db=sqlite3.connect(source)
    try:
        db.execute('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER NOT NULL,payload BLOB NOT NULL)')
        db.execute('CREATE TABLE typed(i INTEGER,s TEXT,b BLOB,f REAL,n TEXT)')
        db.execute('INSERT INTO typed(rowid,i,s,b,f,n) VALUES(17,?,?,?,?,?)',(4,'synthetic',b'\x00\xff',-2.5,None))
        db.execute('CREATE TABLE keyed(k TEXT PRIMARY KEY,v INTEGER) WITHOUT ROWID')
        db.executemany('INSERT INTO keyed VALUES(?,?)',[('z',2),('a',1)])
        for tag in ('before','after'):
            raw=json.dumps({'sequence_id':'synthetic','tag':tag,'rows':list(range(65))},sort_keys=True,separators=(',',':')).encode()
            db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',
                       (hashlib.sha256(raw).hexdigest(),len(raw),zlib.compress(raw)))
        db.commit()
    finally:db.close()
    compact=root/'positive.sqlite'
    report=writer.compact(source,compact,sha(source),max_output_bytes=4*1024**2,min_free_bytes=RESERVE)
    receipt=compact.with_suffix('.sqlite.storage.json')
    proof=independent_check(checker,source,compact,receipt,root/'positive-check',True)
    if proof['witnesses']!=2:raise ValueError('complete synthetic witnesses required')
    for case in ('typed-value','missing-witness','corrupt-chunk'):
        path=root/(case+'.sqlite');shutil.copyfile(compact,path)
        db=sqlite3.connect(path)
        try:
            if case=='typed-value':db.execute('UPDATE typed SET i=i+1')
            elif case=='missing-witness':db.execute('DELETE FROM priority_probe_witnesses WHERE sha=(SELECT sha FROM priority_probe_witnesses LIMIT 1)')
            else:db.execute("UPDATE priority_witness_chunks SET payload=X'00' WHERE sha=(SELECT sha FROM priority_witness_chunks LIMIT 1)")
            db.commit()
        finally:db.close()
        forged=dict(report,output_sha256=sha(path),output_bytes=path.stat().st_size)
        if case=='missing-witness':forged['witnesses']=1
        forged_path=root/(case+'.storage.json');write(forged_path,forged)
        # Coherent physical hashes deliberately permit the checker to reach
        # independent typed/key/chunk checks rather than only a SHA mismatch.
        independent_check(checker,source,path,forged_path,root/(case+'-check'),False)
    write(root/'controls-complete.json',{'positive_complete_storage_passed':True,
          'typed_value_missing_witness_corrupt_chunk_all_rejected':True,
          'synthetic_only':True,'real_numeric_or_model_called':False})


def main():
    if sys.platform!='linux' or not __debug__:raise ValueError('Linux without optimized assertions required')
    grant_path=ordinary(CONTROL/'actual-human-authorization.json')
    grant=json.loads(grant_path.read_bytes())
    if (grant.get('approved') is not True or grant.get('scope')!='original1337_0087_independent_compact_storage_once'
            or type(grant.get('maximum_attempts')) is not int or grant['maximum_attempts']!=1
            or grant.get('automatic_retry') is not False):raise ValueError('explicit storage-only once grant required')
    out=CONTROL/'output/attempt-once';out.mkdir(exist_ok=False)
    started=time.monotonic();terminal={'passed':False,'sequence':'0087','seed':1337,
        'numeric_or_model_called':False,'pool_started':False,'live_tasks_changed':False,
        'source_deleted':False,'Mac_computation':False,'full_teacher_or_paper_accepted':False,
        'automatic_retry':False}
    try:
        paths,pins=check_sources();write(out/'source-pins.json',pins)
        if pins['actual_grant_sha256']!=sha(grant_path):raise ValueError('stage grant binding mismatch')
        observed=resource_observation();write(out/'resources-before.json',observed)
        if observed['free_disk_bytes']<MAX_OUTPUT_BYTES+RESERVE+CONTROL_OVERHEAD or observed['MemAvailable_bytes']<RESERVE:
            raise ValueError('original storage reserve or memory admission not met')
        spec=importlib.util.spec_from_file_location('unchanged_storage_writer',paths['writer'])
        writer=importlib.util.module_from_spec(spec);spec.loader.exec_module(writer)
        synthetic_controls(writer,paths['independent_checker'],out)
        source=ordinary(SOURCE);before=identity(source)
        if source.stat().st_size!=SOURCE_BYTES or sha(source)!=SOURCE_SHA:raise ValueError('original0087 bytes differ')
        real=out/'real';real.mkdir();compact=real/'sequence0087.compact.sqlite'
        producer=writer.compact(source,compact,SOURCE_SHA,max_output_bytes=MAX_OUTPUT_BYTES,min_free_bytes=RESERVE)
        independent=independent_check(paths['independent_checker'],source,compact,
            compact.with_suffix('.sqlite.storage.json'),real/'independent-check',True)
        if identity(source)!=before or sha(source)!=SOURCE_SHA:raise ValueError('source changed during storage qualification')
        if independent['source_sha256']!=SOURCE_SHA or independent['compact_sha256']!=producer['output_sha256']:
            raise ValueError('distinct original and compact identities must match both checks')
        for key,path in paths.items():
            if sha(path)!=pins['files'][key]['sha256']:raise ValueError('source changed during execution')
        if 'torch' in sys.modules:raise ValueError('storage-only entry imported Torch')
        terminal.update(passed=True,storage_only_qualified=True,original_database_sha256=SOURCE_SHA,
            compact_database_sha256=sha(compact),compact_bytes=compact.stat().st_size,
            independent_report_sha256=sha(real/'independent-check/independent-storage.json'))
    except BaseException as error:
        terminal.update(error_type=type(error).__name__,error=str(error))
        (out/'failure-traceback.log').write_text(traceback.format_exc())
    terminal['wall_seconds']=time.monotonic()-started
    write(out/'terminal.json',terminal)
    files={str(p.relative_to(out)):{'bytes':p.stat().st_size,'sha256':sha(p)}
           for p in sorted(out.rglob('*')) if p.is_file()}
    write(out/'complete-output-SHA-readback.json',{'files':files,'storage_only':True,
          'all_outputs_full_SHA_read':True,'numeric_qualification':False,'automatic_retry':False})
    print(json.dumps(terminal),flush=True)
    return 0 if terminal['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
