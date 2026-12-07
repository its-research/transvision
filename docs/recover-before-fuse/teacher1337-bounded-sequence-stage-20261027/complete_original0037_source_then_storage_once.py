"""Continue current0037 source into lossless external storage; never run math."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

P = Path(__file__).resolve().parent
W = P.parents[2]
BASE = Path('/Volumes/Data/test/recover-before-fuse')
SOURCE = BASE/'teacher1337-rank3-sequence0037-direct-source-readback-20261028T0640'
OUT = BASE/'teacher1337-original0037-source-bound-lossless-storage-20261028T0650'
PINS = {
    P/'read_original0037_direct_source_once.py': '98f2db29c098fbc4badd1ff61c0068a59eb8df0a05bc7284b80d25f1aa005cfc',
    W/'tools/event_track_v2x/compact_teacher_database.py': 'fce8ef35bfb2cfa9f1e1aacf25ff01d47722c04c4dca2bc4aeb7f4603360422a',
    W/'transvision/models/event_track_v2x/compact_witness_storage.py': 'a7e8a12ccd5bc1e063b9c7c6e1262a525a9783fa377bbd81448ecfe148551895',
    P/'verify_original_compact_pair_storage.py': 'f1537aa88599699f8367533d73d64f7c6cd64894e44acf8760314290c5d73c61',
    W/'tools/event_track_v2x/compact_teacher_reader.py': '56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10',
    W/'tools/event_track_v2x/verify_compact_teacher_collection.py': 'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4',
}
ARCHIVE_SHA = '6b85ea0369aeb9b4fab95239870da9effb69a79110388c717e96e1fccad0b8dd'
RAW_SHA = 'a55d674c54a44b3941ed2995c401eafe5da56a8028531007fc247851e25ed385'
CAP = 8*1024**3
RESERVE = 120*1024**3


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for raw in iter(lambda: f.read(4*1024**2), b''):
            h.update(raw)
    return h.hexdigest()


def ordinary(path):
    assert path.is_absolute() and path.is_relative_to(BASE)
    assert path.is_file() and not any(q.is_symlink() for q in (path,*path.parents))
    return path


def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def bindings():
    for path, pin in PINS.items():
        assert sha(ordinary(path)) == pin, str(path)
    controls = json.loads((P/'original-compact-pair-storage-independent-controls-20261028.json').read_bytes())
    assert controls['checks_passed'] == 7
    assert controls['audit_entry_sha256'] == PINS[P/'verify_original_compact_pair_storage.py']


def source_ready():
    terminal = SOURCE/'sequence0037-original-source-terminal-readback.json'
    if not terminal.exists():
        return None
    receipt = json.loads(ordinary(terminal).read_bytes())
    assert receipt['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert receipt['sequence'] == '0037' and receipt['rank'] == 3
    assert receipt['registered_archive_bytes_before_and_after'] == 50704915030
    assert receipt['registered_archive_SHA_before_and_after'] == ARCHIVE_SHA
    assert receipt['complete_original_archive_stream_SHA_passed']
    assert receipt['all42_original_file_member_SHA_passed']
    assert receipt['all7_original_directory_members_checked']
    assert receipt['actual_SSH_transfer_exit_code'] == 0
    assert json.loads((SOURCE/'actual-SSH-observed-exit.json').read_bytes())['actual_exit_code'] == 0
    inventory_path = P.parent/'teacher-compact-storage-20261014/remaining-teacher-complete-inventory-readback-20261015/rank-3.json'
    assert sha(ordinary(inventory_path)) == '31021c718aafbc85c8977dc85312b66e29d98adefd5f8a85e32a24a061c89f8f'
    inventory = json.loads(inventory_path.read_bytes())
    expected = {r['name']: r for r in inventory['files'] if r['name'].startswith('rank-3/0037/')}
    rows = receipt['all7_selected_files_external_full_SHA_readback']
    assert len(rows) == len(expected) == 7
    found = set()
    for r in rows:
        name = r['archive_member']
        assert name in expected and name not in found
        f = ordinary(Path(r['path']))
        assert f == SOURCE/'original0037'/Path(name).name
        assert f.stat().st_size == r['bytes'] == expected[name]['bytes']
        assert sha(f) == r['sha256'] == expected[name]['sha256']
        found.add(name)
    assert found == set(expected)
    plan = json.loads((SOURCE/'original0037/plan.json').read_bytes())
    native = json.loads((SOURCE/'original0037/receipt.json').read_bytes())
    assert plan['expected_sequences'] == native['completed_sequences'] == ['0037']
    assert plan['expected_events'] == native['completed_events'] and plan['expected_events'] > 0
    assert plan['fixture'] is native['fixture'] is False
    assert plan['configuration']['allocation'] == 'teacher'
    assert plan['protocol']['dataset'] == 'spd' and plan['protocol']['split'] == 'train'
    assert native['databases'] == {'0037': {'path':'sequence-0.sqlite','sha256':RAW_SHA}}
    return {'source_receipt':str(terminal), 'source_receipt_sha256':sha(terminal),
            'events':plan['expected_events'], 'all_original7_SHA_reread':True,
            'original_archive_sha256':ARCHIVE_SHA, 'raw_source_sha256':RAW_SHA,
            'source_files':rows, 'numeric_execution':False}


def stage(label, args):
    bindings()
    with (OUT/(label+'.log')).open('x') as log:
        child = subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=log,stderr=subprocess.STDOUT)
        save(OUT/(label+'-started.json'), {'at':datetime.datetime.now().astimezone().isoformat(),
              'PID':child.pid,'argv':list(map(str,args)), 'numeric_execution':False})
        while True:
            try:
                code = child.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(json.dumps({'stage':label,'same_PID':child.pid,'numeric_execution':False}),flush=True)
    save(OUT/(label+'-observed-exit.json'), {'observed_exit_code':code,'automatic_retry':False})
    assert code == 0, 'Preserve failed storage stage; no automatic retry'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preflight-only', action='store_true')
    a = ap.parse_args()
    bindings()
    ready = source_ready()
    claim = json.loads((P/'original0037-direct-source-read-local-once.json').read_bytes())
    actual = subprocess.run(['ps','-p',str(claim['PID']),'-o','command='],capture_output=True,text=True)
    live = actual.returncode == 0 and 'read_original0037_direct_source_once.py' in actual.stdout
    if a.preflight_only:
        print(json.dumps({'pinned_storage_sources_passed':True,'complete_original_source_ready':ready is not None,
              'actual_current_source_process_live':live,'storage_started':False,'numeric_started':False}))
        return
    assert ready or live, 'No current source attempt; do not restart it'
    assert not OUT.exists() and not any(q.is_symlink() for q in (OUT,*OUT.parents))
    save(P/'complete-original0037-source-then-storage-once.json', {
         'at':datetime.datetime.now().astimezone().isoformat(),'PID':os.getpid(),
         'source_PID':claim['PID'],'output':str(OUT),'source_restarted':False,
         'numeric_execution':False,'automatic_retry':False,
         'source_pins':{str(f):v for f,v in PINS.items()}})
    while ready is None:
        r = subprocess.run(['ps','-p',str(claim['PID']),'-o','command='],capture_output=True,text=True)
        live = r.returncode == 0 and 'read_original0037_direct_source_once.py' in r.stdout
        print(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),
              'waiting_current_source_PID':claim['PID'],'actual_source_live':live,
              'storage_started':False,'source_restarted':False}),flush=True)
        if not live:
            save(P/'original0037-storage-held-source-handle-missing.json', {
                 'source_handle_missing':True,'storage_started':False,'source_restarted':False})
            return
        time.sleep(60)
        bindings()
        ready = source_ready()
    assert shutil.disk_usage(OUT.parent).free > 2*CAP+RESERVE
    OUT.mkdir()
    save(OUT/'original7-source-qualification.json',ready)
    failure = None
    try:
        raw = SOURCE/'original0037/sequence-0.sqlite'
        compact = OUT/'sequence0037.compact.sqlite'
        stage('original-lossless-compaction',[W/'tools/event_track_v2x/compact_teacher_database.py',
              '--source',raw,'--source-sha256',RAW_SHA,'--destination',compact,
              '--max-output-bytes',CAP,'--min-free-bytes',RESERVE])
        report = compact.with_suffix('.sqlite.storage.json')
        stage('independent-original-storage-readback',[P/'verify_original_compact_pair_storage.py',
              '--source',raw,'--source-sha256',RAW_SHA,'--compact',compact,
              '--compact-sha256',sha(compact),'--storage-receipt',report,
              '--receipt-sha256',sha(report),'--output',OUT/'independent-storage-readback.json'])
        proof = json.loads((OUT/'independent-storage-readback.json').read_bytes())
        assert proof['all_original_witness_bytes_independently_equal']
        assert proof['all_original_nonwitness_typed_tables_independently_equal']
        bindings()
        spec = importlib.util.spec_from_file_location('frozen_lossless_seal_only',W/'tools/event_track_v2x/compact_teacher_database.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        seal = module.seal_compressed(compact,OUT/'sequence0037.compact.sqlite.gz',sha(compact),
                                       max_output_bytes=CAP,min_free_bytes=RESERVE)
        save(OUT/'sealed-compact-full-byte-readback.json',seal)
        save(OUT/'source-bound-lossless-storage-complete.json', {
             'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0037','seed':1337,
             'source_archive_sha256':ARCHIVE_SHA,'source_receipt_sha256':ready['source_receipt_sha256'],
             'raw_SQLite_sha256':RAW_SHA,'compact_SQLite_sha256':sha(compact),
             'storage_receipt_sha256':sha(report),'independent_storage_proof_sha256':sha(OUT/'independent-storage-readback.json'),
             'sealed':seal,'original_physical_database_byte_identity':False,
             'all_original_schema_noninternal_tables_and_witness_bytes_verified':True,
             'source_and_all_intermediate_files_preserved':True,'numeric_execution':False,
             '112_transfer_and_numeric_admission_still_required':True,
             'teacher_modified':False,'full46_accepted':False,'full_A_K_complete':False})
    except BaseException as error:
        failure = {'type':type(error).__name__,'reason':str(error)}
        raise
    finally:
        save(OUT/'storage-pipeline-terminal.json', {'at':datetime.datetime.now().astimezone().isoformat(),
             'failure':failure,'automatic_retry':False,'source_deleted':False,'numeric_execution':False})


if __name__ == '__main__':
    main()
