"""Qualified CPU-shard candidate around the unchanged numerical oracle.

The complete historical control gate is called unchanged before any database
open. Missing historical bytes are a hold, never replaced by metadata placeholders.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,sys,time,traceback
from runtime_readonly import inspect_numpy_blas

P=Path(__file__).resolve().parent
# P lives under paper-readiness-replan; the immutable Q family is its sibling.
Q=P.parent.parent/'V2V-fresh-state-query-cache-candidate-20261027'
REFERENCE_SHA='278edc0b7ffa1bee29f8417260bcaa39921ea12040b3de184db384acc8014912'
CANDIDATE_SHA='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
ORIGINAL_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
QUALIFICATION_SHA='a5de6c5a062f2692ea17642107add9bdfa9678e48496436bab5087a8de9d57a7'
MANIFEST_SHA='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module

def sources(route,route_sha):
    assert not sys.flags.optimize and sha(route)==route_sha
    r=json.loads(Path(route).read_bytes())
    assert r['kind']=='V2V_original_qualified_cache_Linux_runtime_adapter_candidate_v1'
    assert r['semantic_ATOL_RTOL']==[1e-8,1e-8]
    for name,pin in r['adapter_sources'].items():
        assert Path(name).name==name and sha(P/name)==pin
    assert sha(Q/'qualified_query_cache_entry.py')==REFERENCE_SHA
    assert sha(Q/'oracle_query_cache_candidate.py')==CANDIDATE_SHA
    return load('unchanged_complete_cache_qualification',Q/'qualified_query_cache_entry.py')

def validate_complete_qualification(route,route_sha):
    reference=sources(route,route_sha)
    # This exact function validates original control counts, all historical
    # input/report bytes, the frozen manifest, and numerical AST equivalence.
    manifest=reference.validate_qualification()
    assert manifest['atol']==manifest['rtol']==1e-8
    return reference,manifest

def selected_environment():
    return {k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--route',type=Path,required=True);ap.add_argument('--route-sha256',required=True)
    ap.add_argument('--runtime-only',action='store_true');ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--database',type=Path);ap.add_argument('--database-sha256');ap.add_argument('--output',type=Path)
    a=ap.parse_args();sources(a.route,a.route_sha256)
    import numpy
    pools=inspect_numpy_blas(numpy)
    if a.runtime_only:
        print(json.dumps(dict(Linux_runtime_only=True,NumPy=numpy.__version__,BLAS=pools,historical_control_qualification_performed=False,numeric_attempt_consumed=False,resource_settings_changed=False)))
        return
    reference,manifest=validate_complete_qualification(a.route,a.route_sha256)
    if a.preflight_only:
        print(json.dumps(dict(complete_original_control_and_source_gate_passed=True,Linux_runtime_passed=True,numeric_attempt_consumed=False)))
        return
    assert a.database and a.database.is_absolute() and a.database.is_file() and a.database_sha256
    assert a.output and a.output.is_absolute() and not a.output.exists()
    assert sha(a.database)==a.database_sha256
    before_environment=selected_environment();a.output.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();cpu=time.process_time()
    binding=dict(kind='fresh_state',entry_sha256=sha(__file__),manifest_sha256=MANIFEST_SHA,
        original_source_sha256=ORIGINAL_SHA,qualified_candidate_sha256=CANDIDATE_SHA,
        qualification_readback_sha256=QUALIFICATION_SHA,reference_qualified_entry_sha256=REFERENCE_SHA,
        runtime_adapter='Linux_frozen_oracle_cpu_shards_candidate_v1',runtime_route_sha256=a.route_sha256,
        database=str(a.database),database_sha256=a.database_sha256,NumPy=numpy.__version__,BLAS=pools,
        original_checker_replaced=False,automatic_retry=False,resource_settings_changed=True,
        selected_environment=before_environment,started_at=datetime.datetime.now().astimezone().isoformat())
    binding.update(parallel_engine_sha256=sha(P/'parallel_fresh_state.py'),requested_cpu_processes=int(os.environ.get('V2V_FRESH_STATE_PROCESSES','4')),original_qualified_linux_entry_sha256=sha(P/'qualified_query_cache_linux_entry.py'))
    (a.output/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
    failure=None
    try:
        module=load('unchanged_qualified_query_numerics',Q/'oracle_query_cache_candidate.py')
        assert module.ATOL==module.RTOL==1e-8
        def progress(row):print(json.dumps(dict(kind='fresh_state',qualified_query_cache=True,progress=row)),flush=True)
        from parallel_fresh_state import verify_parallel
        workers=int(os.environ.get('V2V_FRESH_STATE_PROCESSES','4'))
        result,execution=verify_parallel(a.database,a.database_sha256,Q/'oracle_query_cache_candidate.py',CANDIDATE_SHA,workers=workers,progress=progress)
        assert sha(a.database)==a.database_sha256
        assert selected_environment()==before_environment and inspect_numpy_blas(numpy)==pools
        validate_complete_qualification(a.route,a.route_sha256)
        report=dict(binding=binding,result=result,parallel_execution=execution,wall_seconds=time.monotonic()-start,coordinator_CPU_seconds=time.process_time()-cpu,
            thread_settings_unchanged=True,full_tracker_accepted=False,formal_same_resource_measurement=False)
        (a.output/'result.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    except BaseException:
        failure=traceback.format_exc()
        (a.output/'failure.json').write_text(json.dumps(dict(traceback=failure,automatic_retry=False))+'\n')
        raise
    finally:
        (a.output/'terminal.json').write_text(json.dumps(dict(wall_seconds=time.monotonic()-start,failure=failure,automatic_retry=False))+'\n')

if __name__=='__main__':main()
