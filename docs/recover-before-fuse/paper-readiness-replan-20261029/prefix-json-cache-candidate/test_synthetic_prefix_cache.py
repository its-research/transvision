"""Software controls only: synthetic inputs, no real teacher execution."""
import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
ROOT = HERE.parents[3]
OLD = ROOT/'docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/independent-reader-payload-cache-candidate-20261028/independent-snapshot-tree-cache-source-bound-v2-20261028'
SOURCE = BASE/'source-freezes/rbf-independent-exclusive-teacher-capacity-model-bound-v1-20261002/trajectory.py'
FIXTURES = BASE/'artifacts/rbf-exclusive-teacher-initial-trajectory-Linux-CPU-controls-v1-20261002'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name,path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def reject(call):
    try: call()
    except (AssertionError,ValueError,TypeError,KeyError,OverflowError): return True
    raise AssertionError('malformed synthetic control unexpectedly accepted')


def main():
    out = HERE/'synthetic-controls.json'
    assert not out.exists()
    assert sha(SOURCE) == '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
    candidate = module('prefix_json_candidate',HERE/'prefix_json_cache.py')
    helper = candidate.load_binding_helper(OLD/'snapshot_cache.py')
    trajectory = module('prefix_frozen_trajectory',SOURCE)
    numeric = trajectory.numeric
    frozen_snapshot = numeric.snapshot
    helper.verify_frozen_numeric(numeric)
    controls=[]
    cache=candidate.PrefixJSONCache(json)
    for payload in ['[]','[0,1,-2,7]','[3,3,0]',' [0, 1]\n']:
        a=cache.loads(payload); a.append(999)
        b=cache.loads(payload)
        assert b==json.loads(payload) and a is not b
    controls.append('flat integer list cached with a fresh mutable result per call')
    for payload in ['[true]','[1.0]','[[1]]','{"a":[1]}','null','"a"','NaN','[Infinity]']:
        before=cache.stats()['entries']; got=cache.loads(payload)
        assert cache.stats()['entries']==before
        if payload not in ['NaN','[Infinity]']: assert got==json.loads(payload)
    controls.append('noninteger and nested values bypass without semantic changes')
    for payload in ['[','[1,]','{"x":','[01]','[1e]']:
        expected=actual=None
        try: json.loads(payload)
        except json.JSONDecodeError as error: expected=(str(error),error.pos,error.lineno,error.colno)
        try: cache.loads(payload)
        except json.JSONDecodeError as error: actual=(str(error),error.pos,error.lineno,error.colno)
        assert expected==actual and expected is not None
    controls.append('invalid JSON exception details exactly preserved')
    assert cache.loads(b'[1]')==[1]
    assert cache.loads('[1]',parse_int=str)==['1']
    assert cache.loads('{"x":1}',object_hook=lambda x:sorted(x))==['x']
    controls.append('bytes input and custom decoder hooks bypass')
    bounded=candidate.PrefixJSONCache(json,max_entries=1,max_key_chars=12,max_item_chars=8)
    for payload in ['[1]','[2]','[1]','[12345678]']: assert bounded.loads(payload)==json.loads(payload)
    assert bounded.stats()['evictions']==2 and bounded.stats()['bypasses']==1
    assert bounded.stats()['key_chars']<=12
    controls.append('LRU entry/key/oversize bounds respected')
    reject(lambda:candidate.PrefixJSONCache(json,max_entries=True))
    reject(lambda:candidate.PrefixJSONCache(json,max_key_chars=-1))
    controls.append('invalid cache bounds rejected')
    saved=numeric.tree_module.RTOL; numeric.tree_module.RTOL=1e-4
    try: reject(lambda:candidate.installed(numeric,helper).__enter__())
    finally: numeric.tree_module.RTOL=saved
    controls.append('changed tree tolerance rejected')
    saved=numeric.RootTree._verify; numeric.RootTree._verify=lambda self:None
    try: reject(lambda:candidate.installed(numeric,helper).__enter__())
    finally: numeric.RootTree._verify=saved
    controls.append('changed frozen tree code rejected')
    try:
        with candidate.installed(numeric,helper): raise RuntimeError('synthetic exception')
    except RuntimeError: pass
    assert numeric.tree_module.json is json and numeric.snapshot is frozen_snapshot
    controls.append('restoration after exception and original snapshot identity retained')
    with candidate.installed(numeric,helper):
        reject(lambda:candidate.installed(numeric,helper).__enter__())
    controls.append('nested global hook rejected')
    matrix=json.loads((FIXTURES/'witness-matrix.json').read_bytes())
    acceptance=json.loads((FIXTURES/'acceptance.json').read_bytes())
    cases=[]
    for item in matrix['cases']:
        source=FIXTURES/'unpack/case-databases'/item['database']['path']
        digest=sha(source); assert digest==item['database']['sha256']
        a=trajectory.verify_database(source,digest)
        with candidate.installed(numeric,helper) as memo:
            b=trajectory.verify_database(source,digest)
            stats=memo.stats()
        a.pop('elapsed_seconds'); b.pop('elapsed_seconds')
        assert a==b and stats['hits']>0 and sha(source)==digest
        cases.append(dict(key=item['key'],events=a['events'],labels=a['labels'],all_results_exact_except_elapsed=True,parser_stats=stats))
    negatives=[]
    for item in acceptance['malformed_controls_refused']:
        source=FIXTURES/'mutations'/(item['control']+'.sqlite')
        digest=sha(source); assert digest==item['database_sha256']
        reject(lambda:trajectory.verify_database(source,digest))
        with candidate.installed(numeric,helper): reject(lambda:trajectory.verify_database(source,digest))
        assert numeric.tree_module.json is json and sha(source)==digest
        negatives.append(item['control'])
    # Reuse an existing synthetic builder only; neither it nor the original is altered.
    large_path=OLD/'test_large_synthetic_snapshot.py'
    large=module('existing_synthetic_builder',large_path)
    value=large.synthetic_snapshot(numeric,2000)
    observations=[]
    for order in [('baseline','candidate'),('candidate','baseline'),('baseline','candidate')]:
        trial={}
        for mode in order:
            start=time.perf_counter(); cpu=time.process_time()
            if mode=='candidate':
                with candidate.installed(numeric,helper) as memo:
                    for _ in range(10): tree=numeric.snapshot(value)
                    stats=memo.stats()
            else:
                for _ in range(10): tree=numeric.snapshot(value)
                stats=None
            trial[mode]=dict(wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
                             digest=large.tree_digest(tree),mass=numeric.mass(value,tree),parser_stats=stats)
        assert trial['baseline']['digest']==trial['candidate']['digest']
        assert trial['baseline']['mass']==trial['candidate']['mass']
        observations.append(dict(order=order,**trial))
    with candidate.installed(numeric,helper):
        good=numeric.snapshot(value)
        for field,replacement in [(6,'[0]'),(7,'0'*64)]:
            bad=copy.deepcopy(value); bad['prefixes'][0][field]=replacement
            reject(lambda:numeric.snapshot(bad))
    controls.append('cached decoding does not skip repeated tree or digest rejection')
    assert numeric.tree_module.json is json and numeric.snapshot is frozen_snapshot
    helper.verify_frozen_numeric(numeric)
    report=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='synthetic_prefix_JSON_parser_cache_controls',
                candidate_sha256=sha(HERE/'prefix_json_cache.py'),control_entry_sha256=sha(Path(__file__)),
                binding_helper_sha256=sha(OLD/'snapshot_cache.py'),synthetic_builder_sha256=sha(large_path),
                frozen_trajectory_sha256=sha(SOURCE),frozen_numeric_sha256=sha(numeric.__file__),
                frozen_tree_sha256=sha(numeric.tree_module.__file__),cases=cases,negative_trajectory_cases=negatives,
                extra_controls=controls,large_synthetic_2000_nodes_10_calls=observations,
                all_full_synthetic_trajectory_results_equal=True,arithmetic_or_tree_check_skipped=False,
                real0010_or_other_real_sequence_run=False,remote_jobs_modified=False,
                full0010_repair_or_wall_limit_pass=False,formal_resource_benchmark=False,
                numerical_scientific_acceptance=False)
    with out.open('x') as f: json.dump(report,f,indent=2,ensure_ascii=False); f.write('\n')
    print(json.dumps(dict(report=str(out),sha256=sha(out),cases=len(cases),rejected=len(negatives),
                         extra_controls=len(controls),wall_pairs=[{k:v[k]['wall_seconds'] for k in ['baseline','candidate']} for v in observations])))


if __name__=='__main__': main()
