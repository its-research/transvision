"""First factor-only check for0060 after its running target attempt passes final collection."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback

FACTOR_SOURCE = '6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'
FACTOR_FUNCTION = '349423d30e6cff74efc13e0e3b1838e544d9f677193b176b0e437f126774c740'
QUALIFIED_WRAPPER = '34c618031bf2c8d8f5cdb1e0fd1ef14a563c77a511890828f56d6df78864b17d'
READER_PINS = {
    'compact_teacher_reader.py': '56d315746ef08186622898e7bf19723951a87b73c89cfcb1c1f6719cbdf84b10',
    'verify_compact_teacher_collection.py': 'ed4df7fc528e46406cbcb3f25a1fe744de336a6a21bcfbfd75240071acdc7aa4',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    return path


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def loaders():
    source = ordinary('/factor-source/frozen-factor-collector.py')
    wrapper = ordinary('/factor-source/runner.py')
    assert sha(source) == FACTOR_SOURCE and sha(wrapper) == QUALIFIED_WRAPPER
    spec = importlib.util.spec_from_file_location('qualified_raw_factor_functions', wrapper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    verify, function_sha = module.frozen_factor(source)
    assert function_sha == FACTOR_FUNCTION
    for name, pin in READER_PINS.items():
        assert sha(ordinary(Path('/reader')/name)) == pin
    sys.path.insert(0, '/reader')
    from compact_teacher_reader import open_compressed
    from verify_compact_teacher_collection import table_digest
    return verify, open_compressed, table_digest


def software_check():
    import gzip
    import sqlite3
    import tempfile
    verify, opened, digest = loaders()
    output = Path('/output/software-control')
    output.mkdir(exist_ok=False)
    source = output/'generated.sqlite'
    db = sqlite3.connect(source)
    db.executescript('CREATE TABLE observations(i INTEGER PRIMARY KEY,node_id TEXT,raw BLOB,sha TEXT);'
                     'CREATE TABLE potentials(i INTEGER,p INTEGER,w REAL);'
                     'CREATE TABLE priority_probe_witnesses(sha TEXT,raw_bytes INTEGER,payload BLOB);'
                     'CREATE TABLE priority_witness_chunks(sha TEXT,raw_bytes INTEGER,payload BLOB);')
    raw = json.dumps(dict(features=[0.0]*141+[1e-6],state_us=1100)).encode()
    db.execute('INSERT INTO observations VALUES(0,?,?,?)', ('n',raw,hashlib.sha256(raw).hexdigest()))
    denominator = 2+math.log(math.exp(-1)+1)
    db.executemany('INSERT INTO potentials VALUES(0,?,?)', [(-1,1-denominator+1.5e-4),(5,2-denominator)])
    db.commit()
    tables = {name:digest(db,name) for name in ('observations','potentials')}
    db.close()
    packed = output/'generated.sqlite.gz'
    with source.open('rb') as src, gzip.open(packed,'xb') as dst:
        for block in iter(lambda:src.read(1024**2),b''):
            dst.write(block)
    scratch = output/'scratch'
    scratch.mkdir()
    pins = dict(stored_sha256=sha(packed), decoded_sha256=sha(source),
                decoded_bytes=source.stat().st_size, scratch_parent=scratch,
                max_scratch_bytes=2*1024**3, min_free_bytes=8*1024**3)
    with opened(packed, **pins) as db:
        assert all(digest(db,name)==value for name,value in tables.items())
        physical = Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1]=='main'))
        result = verify(physical,[dict(row=0,node_id='n',context_indices=[5,6],logits=[1,2])],1000)
        assert result['rows']==1 and result['max_abs_error']>1e-4
    assert not list(scratch.iterdir()) and packed.is_file() and source.is_file()
    rejected = False
    try:
        with opened(packed, **dict(pins,stored_sha256='0'*64)):
            raise AssertionError('wrong SHA admitted')
    except ValueError:
        rejected = True
    assert rejected
    proof = dict(frozen_factor_source_SHA=FACTOR_SOURCE, frozen_factor_function_SHA=FACTOR_FUNCTION,
                 reader_pins=READER_PINS, generated_only=True, actual_model_or_teacher_input_read=False,
                 checks=['generated_gzip_full_decode_SHA','original_typed_tables_equal',
                         'same_frozen_factor_relative_tolerance','wrong_compressed_SHA_rejected',
                         'success_private_scratch_released_originals_retained'],
                 original_ATOL_RTOL=[1e-4,1e-4], new_resource_caps=False)
    write(output/'result.json',proof)
    print(json.dumps(proof),flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--software-check',action='store_true')
    ap.add_argument('--contract',type=Path)
    ap.add_argument('--contract-sha256')
    a = ap.parse_args()
    assert not sys.flags.optimize and sys.platform=='linux'
    if a.software_check:
        software_check()
        return
    assert a.contract and sha(ordinary(a.contract))==a.contract_sha256
    c = json.loads(a.contract.read_bytes())
    assert c['kind']=='original1337_one_compact0060_first_factor_contract_v1'
    assert {r['sequence'] for r in c['cases']}=={'0060'}
    assert c['required_factor_rows']==9835 and c['teacher_targets_reexecuted'] is False
    output = Path('/output/numeric')
    output.mkdir(exist_ok=False)
    started = time.monotonic()
    failure = None
    write(output/'started.json',dict(contract_SHA=a.contract_sha256,at=time.time(),
          CPU_affinity_observed=sorted(os.sched_getaffinity(0)),new_resource_caps=False))
    try:
        import numpy
        assert numpy.__version__=='1.26.4'
        verify, opened, table_digest = loaders()
        refs = Path('/reference')
        for name,pin in c['reference_receipts'].items():
            assert sha(ordinary(refs/name))==pin
        manifest=json.loads((refs/'reference-manifest.json').read_bytes())
        assert manifest['assets']==c['reference_assets']
        terminal=json.loads((refs/'terminal.json').read_bytes())
        assert terminal['status']=='completed' and terminal['verified_files']==4 and terminal['verified_bytes']==93178447
        groups={r['sequence']:[] for r in c['cases']}
        counts={}
        for spec in manifest['assets']:
            path=ordinary(refs/(spec['key']+'.jsonl'))
            assert path.stat().st_size==spec['bytes'] and sha(path)==spec['sha256']
            consumed=0
            h=hashlib.sha256()
            with path.open('rb') as stream:
                for line in stream:
                    h.update(line);consumed+=len(line);r=json.loads(line);sid=r['sequence_id']
                    assert r['row']==counts.get(sid,0)
                    counts[sid]=r['row']+1
                    if sid in groups:groups[sid].append(r)
            assert consumed==spec['bytes'] and h.hexdigest()==spec['sha256']
        assert len(counts)==46 and sum(counts.values())==229212
        reports=[]
        for case in c['cases']:
            sid=case['sequence'];meta=Path('/metadata')/sid;sample=Path('/sample')/sid
            assert sha(ordinary(meta/case['prior_contract_name']))==case['prior_contract_SHA']
            docs={}
            for label,spec in case['metadata'].items():
                path=ordinary(meta/spec['name']);assert sha(path)==spec['sha256']
                docs[label]=json.loads(path.read_bytes())
            sealed=docs['sealed'];storage=docs['storage'];source=docs['source_bytes']
            assert source['archive_sha256']==case['original_archive_SHA'] and source['stage']=='source_verified'
            assert storage['source_sha256']==case['original_database_SHA']
            assert storage['all_witness_raw_bytes_equal'] is True
            assert sealed['decoded_sha256']==storage['output_sha256']==case['physical_compact_SHA']
            assert sealed['decoded_bytes']==storage['output_bytes']==case['decoded_bytes']
            assert docs['independent_storage']['status']=='completed' and docs['independent_storage']['all_witnesses_independently_decoded']
            for name in ('plan.json','receipt.json'):
                assert sha(ordinary(sample/name))==source['files'][name]['sha256']
            plan=json.loads((sample/'plan.json').read_bytes());receipt=json.loads((sample/'receipt.json').read_bytes())
            assert plan['expected_sequences']==receipt['completed_sequences']==[sid]
            assert plan['expected_events']==receipt['completed_events']==case['events']
            assert receipt['databases'][sid]['sha256']==case['original_database_SHA']
            assert plan['configuration']==c['configuration'] and plan['cache_sha256']==c['cache_manifest_SHA']
            assert all(plan['model_binding'][key]==value for key,value in c['native_model_binding'].items())
            scratch=output/('scratch-'+sid);scratch.mkdir()
            with opened(sample/'sequence-0.compact.sqlite.gz',stored_sha256=sealed['stored_sha256'],
                    decoded_sha256=sealed['decoded_sha256'],decoded_bytes=sealed['decoded_bytes'],
                    scratch_parent=scratch,max_scratch_bytes=2*1024**3,min_free_bytes=8*1024**3) as db:
                for table in ('observations','potentials'):
                    assert table_digest(db,table)==storage['tables'][table]
                physical=Path(next(r[2] for r in db.execute('PRAGMA database_list') if r[1]=='main'))
                assert len(groups[sid])==case['observations']
                factor=verify(physical,groups[sid],case['origin_us'])
                assert factor['rows']==case['observations'] and factor['atol']==factor['rtol']==1e-4
                assert sha(physical)==case['physical_compact_SHA']
            assert not list(scratch.iterdir())
            item=dict(sequence=sid,original_database_SHA=case['original_database_SHA'],
                physical_compact_SHA=case['physical_compact_SHA'],original_factor_report=factor,
                observations_and_potentials_original_typed_digests_passed=True,
                original_reader_success_scratch_cleanup=True,teacher_target_oracles_reexecuted=False)
            reports.append(item);write(output/('factor-'+sid+'.json'),item)
            print(json.dumps(dict(phase='original_compact_factor_complete',**item)),flush=True)
        assert sum(r['original_factor_report']['rows'] for r in reports)==9835
        for spec in manifest['assets']:assert sha(refs/(spec['key']+'.jsonl'))==spec['sha256']
        assert sha(a.contract)==a.contract_sha256
        write(output/'result.json',dict(seed=1337,source_task=c['source_task'],cases=reports,total_rows=9835,
              original_factor_source_SHA=FACTOR_SOURCE,original_factor_function_SHA=FACTOR_FUNCTION,
              reader_pins=READER_PINS,original_ATOL_RTOL=[1e-4,1e-4],
              teacher_target_oracles_reexecuted=False,full46_accepted=False,priority_training_admitted=False))
    except BaseException:
        failure=traceback.format_exc()
        write(output/'failure.json',dict(traceback=failure,automatic_retry=False))
        raise
    finally:
        write(output/'terminal.json',dict(failure=failure,elapsed_seconds=time.monotonic()-started,
              automatic_retry=False,source_deleted=False,A100_teacher_modified=False))


if __name__=='__main__':
    main()
