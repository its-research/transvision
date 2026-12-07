"""Original complete per-case join loop with an explicit Linux adapter binding.
Only partial coverage is returned. Complete81 coverage is never inferred.
"""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json
from runtime_readonly import BLAS_SHA
import qualified_query_cache_linux_entry as adapter

P=Path(__file__).resolve().parent
Q=P.parent.parent/'V2V-fresh-state-query-cache-candidate-20261027'
JOIN_SHA='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'

def sha(path):return adapter.sha(path)

def require_linux_binding(kind,binding,route,route_sha):
    expected=route['adapter_sources']['qualified_query_cache_linux_entry.py']
    assert kind=='fresh_state' and binding['kind']==kind
    assert binding['entry_sha256']==expected and sha(P/'qualified_query_cache_linux_entry.py')==expected
    assert binding['runtime_route_sha256']==route_sha
    assert binding['runtime_adapter']=='Linux_observed_inherited_resources_v1'
    assert binding['original_source_sha256']==adapter.ORIGINAL_SHA
    assert binding['qualified_candidate_sha256']==adapter.CANDIDATE_SHA
    assert binding['qualification_readback_sha256']==adapter.QUALIFICATION_SHA
    assert binding['reference_qualified_entry_sha256']==adapter.REFERENCE_SHA
    assert binding['NumPy']=='1.26.4' and len(binding['BLAS'])==1
    pool=binding['BLAS'][0]
    assert pool['sha256']==BLAS_SHA and pool['RTLD_NOLOAD'] is True
    assert pool['interfaces'] and all(type(x['threads']) is int and x['threads']>0 for x in pool['interfaces'])
    assert binding['original_checker_replaced'] is False
    assert binding['automatic_retry'] is False and binding['resource_settings_changed'] is False

def original_loop():
    source=Q/'join_full81_qualified_query_cache_candidate.py';assert sha(source)==JOIN_SHA
    tree=ast.parse(source.read_bytes());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='join')
    loop=next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='case')
    preamble=fn.body[:fn.body.index(loop)]
    coverage=[n for n in preamble if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require_coverage']
    assert len(coverage)==1
    preamble=[n for n in preamble if n is not coverage[0]]
    saved=copy.deepcopy(loop)
    assert ast.dump(saved,include_attributes=False)==ast.dump(loop,include_attributes=False)
    return source,preamble,saved

def verify(index_path,index_sha,route_path,route_sha):
    adapter.validate_complete_qualification(route_path,route_sha)
    route=json.loads(Path(route_path).read_bytes());source,preamble,loop=original_loop()
    spec=importlib.util.spec_from_file_location('original_qualified_case_join',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original=module.require_semantic_entry
    def require(kind,binding):
        if binding['entry_sha256']==route['adapter_sources']['qualified_query_cache_linux_entry.py']:
            require_linux_binding(kind,binding,route,route_sha)
        else:
            original(kind,binding)
    namespace=dict(vars(module),index_path=Path(index_path),index_sha=index_sha,require_semantic_entry=require)
    # Original complete-source qualification, model membership, manifests and
    # all original per-case assertions run unchanged in this namespace.
    exec(compile(ast.Module(body=preamble,type_ignores=[]),str(source),'exec'),namespace)
    cases=namespace['idx']['cases'];keys=[(c['seed'],c['sequence_id'],c['delay_us']) for c in cases]
    assert 0<len(keys)<=81 and len(set(keys))==len(keys) and set(keys)<=set(namespace['expected'])
    exec(compile(ast.Module(body=[loop],type_ignores=[]),str(source),'exec'),namespace)
    for case in cases:
        report=namespace['read'](case['fresh_state'])
        if report['binding']['entry_sha256']==route['adapter_sources']['qualified_query_cache_linux_entry.py']:
            assert report['thread_settings_unchanged'] is True
    assert sha(source)==JOIN_SHA
    return dict(counts=namespace['totals'],cases=namespace['results'],original_per_case_loop_AST_unchanged=True,
        original_join_sha256=JOIN_SHA,runtime_route_sha256=route_sha,partial_subset_only=True,
        full81_accepted=False,metrics_complete=False,same_resource_comparison_complete=False,full_A_K_complete=False)
