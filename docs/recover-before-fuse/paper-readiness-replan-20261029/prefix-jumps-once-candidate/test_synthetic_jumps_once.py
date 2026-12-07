"""First synthetic controls of the three-expression structural rewrite."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import importlib.util
import json
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE=Path('/Volumes/Data/test/recover-before-fuse')
OLD=ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028'
TRAJECTORY=BASE/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
FIXTURES=BASE/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def reject(fn):
    try:fn()
    except (ValueError,AssertionError,TypeError,KeyError):return
    raise AssertionError('invalid control accepted')


def main():
    out=HERE/'synthetic-controls.json';assert not out.exists()
    assert sha(TRAJECTORY)=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    assert sha(OLD/'snapshot_cache.py')=='ac4eada813a4c53484531db8321af9abfcfa72ac688a7b6d3628be5e4f49e84e'
    trajectory=load('synthetic_jumps_frozen_trajectory',TRAJECTORY)
    helper=load('synthetic_jumps_source_binding',OLD/'snapshot_cache.py')
    candidate=load('synthetic_jumps_candidate',HERE/'jumps_once.py')
    large=load('synthetic_jumps_builder',OLD/'test_large_synthetic_snapshot.py')
    numeric=trajectory.numeric;original=numeric.RootTree
    matrix=json.loads((FIXTURES/'witness-matrix.json').read_bytes())
    accepted=json.loads((FIXTURES/'acceptance.json').read_bytes())
    cases=[];negative=[]
    for item in matrix['cases']:
        db=FIXTURES/'unpack/case-databases'/item['database']['path'];digest=sha(db)
        assert digest==item['database']['sha256']
        a=trajectory.verify_database(db,digest)
        with candidate.installed(numeric,helper) as observed:b=trajectory.verify_database(db,digest)
        a.pop('elapsed_seconds');b.pop('elapsed_seconds');assert a==b and sha(db)==digest
        assert observed.completed==observed.calls and numeric.RootTree is original
        cases.append(dict(key=item['key'],events=a['events'],labels=a['labels'],all_frozen_results_equal=True,stats=observed.stats()))
    for item in accepted['malformed_controls_refused']:
        db=FIXTURES/'mutations'/(item['control']+'.sqlite');digest=sha(db)
        assert digest==item['database_sha256']
        reject(lambda:trajectory.verify_database(db,digest))
        with candidate.installed(numeric,helper):reject(lambda:trajectory.verify_database(db,digest))
        assert sha(db)==digest;negative.append(item['control'])
    value=large.synthetic_snapshot(numeric,128)
    mutations=[]
    def add(name,modify):
        x=copy.deepcopy(value);modify(x);mutations.append((name,x))
    add('root_digest',lambda x:x['prefixes'][0].__setitem__(7,'0'*64))
    add('root_jump',lambda x:x['prefixes'][0].__setitem__(6,'[0]'))
    add('nonroot_jump',lambda x:x['prefixes'][-1].__setitem__(6,'[]'))
    add('jump_noninteger',lambda x:x['prefixes'][-1].__setitem__(6,'[1.5]'))
    add('jump_malformed_json',lambda x:x['prefixes'][-1].__setitem__(6,'[1,'))
    add('prefix_digest',lambda x:x['prefixes'][-1].__setitem__(7,'1'*64))
    add('parent',lambda x:x['prefixes'][-1].__setitem__(1,0))
    add('depth',lambda x:x['prefixes'][-1].__setitem__(2,2))
    add('choice',lambda x:x['prefixes'][-1].__setitem__(3,900))
    add('previous',lambda x:x['prefixes'][-1].__setitem__(5,3))
    add('duplicate_explicit',lambda x:x.__setitem__('active',[128,128]))
    add('overlapping_frontier',lambda x:x.__setitem__('frontier',[127,128]))
    for name,bad in mutations:
        reject(lambda:numeric.snapshot(bad))
        with candidate.installed(numeric,helper):reject(lambda:numeric.snapshot(bad))
        assert numeric.RootTree is original
    old=numeric.RootTree._verify;numeric.RootTree._verify=lambda self:None
    try:reject(lambda:candidate.installed(numeric,helper).__enter__())
    finally:numeric.RootTree._verify=old
    old=numeric.tree_module.ATOL;numeric.tree_module.ATOL=1e-5
    try:reject(lambda:candidate.installed(numeric,helper).__enter__())
    finally:numeric.tree_module.ATOL=old
    try:
        with candidate.installed(numeric,helper):raise RuntimeError('synthetic failure')
    except RuntimeError:pass
    assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original
    value=large.synthetic_snapshot(numeric,2000);timings=[]
    for order in [('baseline','candidate'),('candidate','baseline'),('baseline','candidate')]:
        trial={}
        for mode in order:
            wall=time.perf_counter();cpu=time.process_time()
            if mode=='candidate':
                with candidate.installed(numeric,helper) as observed:
                    for _ in range(10):tree=numeric.snapshot(value)
                stats=observed.stats()
            else:
                for _ in range(10):tree=numeric.snapshot(value)
                stats=None
            trial[mode]=dict(wall_seconds=time.perf_counter()-wall,CPU_seconds=time.process_time()-cpu,digest=large.tree_digest(tree),mass=numeric.mass(value,tree),stats=stats)
        assert trial['baseline']['digest']==trial['candidate']['digest'] and trial['baseline']['mass']==trial['candidate']['mass']
        timings.append(dict(order=order,**trial))
    helper.verify_frozen_numeric(numeric)
    report=dict(at=datetime.datetime.now().astimezone().isoformat(),candidate_sha256=sha(HERE/'jumps_once.py'),
                control_sha256=sha(Path(__file__)),binding_helper_sha256=sha(OLD/'snapshot_cache.py'),
                frozen_trajectory_sha256=sha(TRAJECTORY),cases=cases,negative_trajectory_cases=negative,
                negative_tree_cases=[x[0] for x in mutations],binding_controls=['changed_verify_rejected','changed_tolerance_rejected','restored_after_exception'],
                large_synthetic_timing=timings,all_synthetic_complete_results_equal=True,
                independent_arithmetic_and_asserts_preserved=True,real_sequences_executed=False,
                full0010_repair_proven=False,numerical_scientific_acceptance=False)
    with out.open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps(dict(report=str(out),sha256=sha(out),positive_cases=len(cases),negative_cases=len(negative)+len(mutations),binding_controls=3,
                         timing_pairs=[{k:v[k]['wall_seconds'] for k in ['baseline','candidate']} for v in timings])))


if __name__=='__main__':main()
