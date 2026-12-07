"""Read-only three-record diagnosis, not a failed sequence retry or acceptance."""
import cProfile
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pstats
import resource
import sys
import time
import zlib

R=Path('/Volumes/Data/test/recover-before-fuse')
DB=Path('/retained/rbf-one-database-ivn9ycwt/state.sqlite')
DB_SHA='36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    request=json.load(sys.stdin)
    cg=Path('/sys/fs/cgroup')
    assert os.sched_getaffinity(0)=={1}
    assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
    assert (cg/'memory.swap.max').read_text().strip()=='0'
    quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
    assert not list(Path('/dev').glob('nvidia*'))
    resource.setrlimit(resource.RLIMIT_FSIZE,(2*1024**2,2*1024**2))
    for name,digest in request['source_pins'].items():assert sha(Path('/job')/name)==digest
    contract=json.loads((Path('/job')/'numeric-contract.json').read_bytes())
    manifest=json.loads((Path('/job')/'oracle-sources.json').read_bytes())
    assert sha(Path('/job')/'numeric-contract.json')=='104683d555f4093b24186a094cdaa5ad0f07ef9a5216378a1c05b583b5bc1584'
    assert sha(Path('/job')/'oracle-sources.json')==contract['metadata']['sources']['sha256']
    for name,spec in manifest['files'].items():assert sha(R/name)==spec['sha256']
    for name,spec in contract['reader_sources'].items():assert sha(Path('/runtime')/name)==spec['sha256']
    folder=R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005'
    sys.path.insert(0,str(folder));sys.path.insert(0,'/runtime')
    spec=importlib.util.spec_from_file_location('profile_frozen_acceptor',folder/'accept_final_refit_capacity_teacher.py')
    acceptor=importlib.util.module_from_spec(spec);spec.loader.exec_module(acceptor)
    _,refs=acceptor.modules();numeric=refs['trajectory'].numeric
    assert numeric.ATOL==numeric.RTOL==1e-8 and 'torch' not in sys.modules
    import compact_teacher_cached_reader_candidate as cached
    profiler=cProfile.Profile();results=[];reads=0;load_seconds=0.
    with cached.open_existing(DB,DB_SHA) as db:
        config=json.loads(db.execute("SELECT v FROM main.meta WHERE k='config'").fetchone()[0])
        size=db.execute('SELECT length(audit) FROM main.events WHERE ordinal=100').fetchone()[0]
        assert 0<size<=16*1024**2
        audit=json.loads(db.execute('SELECT audit FROM main.events WHERE ordinal=100').fetchone()[0])
        def witness(key):
            nonlocal reads,load_seconds
            t=time.perf_counter()
            row=db.execute('SELECT raw_bytes,payload FROM priority_probe_witnesses WHERE sha=?',(key,)).fetchone()
            assert row is not None
            raw=zlib.decompress(row[1]);assert len(raw)==row[0] and hashlib.sha256(raw).hexdigest()==key
            value=json.loads(raw);assert numeric.canonical(value)==raw and value['sequence_id']=='0010'
            reads+=1;load_seconds+=time.perf_counter()-t
            return value
        for selection in audit['allocation_trace']:
            training=selection['allocation_training']
            for record in training['candidates']:
                start=time.perf_counter()
                result=profiler.runcall(numeric.verify_candidate,record,training['causal_search_context'],config,witness)
                results.append({'component':record['component'],'before_sha256':record['probe_witness']['before_sha256'],
                    'after_sha256':record['probe_witness']['after_sha256'],'seconds_with_profile':time.perf_counter()-start,
                    'max_abs_error':result['max_abs_error'],'charged_steps':result['charged_steps']})
                if len(results)==3:break
            if len(results)==3:break
        assert len(results)==3 and reads==6
        cache=db.rbf_witness_cache_info()
    stats=pstats.Stats(profiler).stats
    top=[{'file':name,'line':line,'function':func,'primitive_calls':v[0],'calls':v[1],
          'self_seconds':v[2],'cumulative_seconds':v[3]}
         for (name,line,func),v in sorted(stats.items(),key=lambda item:item[1][3],reverse=True)[:50]]
    out={'status':'completed','scope':'only first3candidate records from retained ordinal100; profiler overhead included',
        'database_sha256':DB_SHA,'ordinal':100,'records':results,'witness_reads':reads,'witness_load_seconds':load_seconds,
        'cache_info':cache,'profile_top_cumulative':top,'CPU_affinity':[1],'RAM_bytes':2*1024**3,'swap_bytes':0,
        'memory_peak_bytes':int((cg/'memory.peak').read_text()),'source_pins':request['source_pins'],
        'full_sequence_replayed':False,'whole_oracle_timing_fraction_established':False,'scientific_acceptance':False}
    with Path('/output/profile.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps({'status':'completed','sample_records':3,'scientific_acceptance':False}),flush=True)


if __name__=='__main__':main()
