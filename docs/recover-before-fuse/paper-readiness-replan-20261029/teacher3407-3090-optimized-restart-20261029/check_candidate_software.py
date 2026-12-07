"""No-numerics controls: source identity, loader, scope restoration and report rejection."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import sys
import tarfile
import datetime

HERE=Path(__file__).resolve().parent
ENTRY=HERE/'entry'
REPO=HERE.parents[3]
SOURCE=REPO/'docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/a100-full46-payload-cache-preparation-20261028/entry'
PACKAGE=REPO/'docs/recover-before-fuse/teacher-a100-numeric-migration-20261026/inputs.tar'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    assert not sys.flags.optimize
    out=HERE/'software-control-results';out.mkdir(exist_ok=False)
    sys.path.insert(0,str(ENTRY))
    import run_mixed_teacher_numeric as driver
    import join_mixed_teacher_numeric as joined
    manifest=ENTRY/'candidate-input-manifest.json';data=driver.read_manifest(manifest,sha(manifest))
    accepted=['new_manifest_and_all_source_pins','old11_new35_exact_producer_identity','all7445_events_and5560061_labels_preserved']
    assert sum(r['serialized_counts']['events'] for r in data['rows'])==7445
    assert sum(r['serialized_counts']['labels'] for r in data['rows'])==5560061
    assert sha(PACKAGE)=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
    with tarfile.open(PACKAGE) as archive:
        raw=archive.extractfile('runtime-and-references.tar.gz').read()
    assert hashlib.sha256(raw).hexdigest()==driver.PACKAGE_SHA
    runtime=out/'runtime-and-references.tar.gz';runtime.open('xb').write(raw)
    expectation=driver.stage_frozen_runtime(runtime,out/'runtime',data['source_bindings'],driver.OLD)
    assert expectation==data['source_expectation_sha256_by_producer'][driver.OLD]
    entry=driver.load_entry(out/'runtime',expectation)
    trajectory,binder=entry.load_oracles();numeric=trajectory.numeric
    assert callable(binder) and callable(numeric.verify_database) and callable(trajectory.verify_database)
    scope=load('_scope_controls',out/'runtime/teacher_jumps_scope.py')
    original=numeric.RootTree;emitted=[]
    original_funcs={name:getattr(numeric,name) for name in ('snapshot','decision','operation_result','canonical','verify_candidate','verify_database')}
    with scope.installed(numeric,emitted.append) as report:
        assert numeric.RootTree is numeric.tree_module.IndependentRootTree and numeric.RootTree is not original
        assert numeric.RootTree.__init__ is original.__init__
        assert all(getattr(numeric,k) is v for k,v in original_funcs.items() if k!='verify_candidate')
        assert numeric.verify_candidate is not original_funcs['verify_candidate']
        assert report['counts']==dict(tree_verifications_started=0,tree_verifications_completed=0,prefix_rows=0)
    assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original
    assert all(getattr(numeric,k) is v for k,v in original_funcs.items())
    assert emitted[-1]['final'] is True and emitted[-1]['tree_verifications_completed']==0
    accepted+=['frozen_runtime_stage_and_actual_loader','teacher_scope_installs_and_restores','original_numeric_functions_unchanged','zero_numeric_tree_calls','read_only_progress_counters']
    try:
        with scope.installed(numeric,emitted.append):raise RuntimeError('synthetic-control')
    except RuntimeError as exc:assert str(exc)=='synthetic-control'
    else:raise AssertionError('synthetic exception swallowed')
    assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original
    assert all(getattr(numeric,k) is v for k,v in original_funcs.items())
    accepted.append('scope_restores_after_exception')
    # Exercise the observer only, with an opaque non-numeric function/result.
    opaque=object();arguments=[];observations=[]
    def opaque_function(*args,**kwargs):
        arguments.append((args,kwargs))
        if kwargs.get('raise_synthetic'):raise LookupError('synthetic-label-failure')
        return opaque
    observed_record=dict(current_phase='numeric',label_counts={p:dict(started=0,completed=0) for p in ('numeric','trajectory')})
    observed=scope.observe_candidate(opaque_function,observed_record,lambda:observations.append('completion'))
    assert observed('sentinel',flag=opaque) is opaque
    assert arguments[-1]==(('sentinel',),{'flag':opaque})
    assert observed_record['label_counts']['numeric']==dict(started=1,completed=1)
    observed_record['current_phase']='trajectory'
    try:observed(raise_synthetic=True)
    except LookupError as error:assert str(error)=='synthetic-label-failure'
    else:raise AssertionError('observed exception lost')
    assert observed_record['label_counts']['trajectory']==dict(started=1,completed=0)
    assert observations==['completion']
    accepted+=['observer_returns_identical_original_object','observer_preserves_arguments','actual_label_counts_separated_by_phase','observer_preserves_exception_and_does_not_count_failure_completed']
    numeric.ATOL=1e-7
    try:
        try:
            with scope.installed(numeric,emitted.append):raise RuntimeError('must not enter')
        except AssertionError:pass
        else:raise AssertionError('looser tolerance admitted')
    finally:numeric.ATOL=1e-8
    accepted.append('changed_tolerance_rejected_before_scope')
    fake=copy.deepcopy(report);fake['counts']=dict(tree_verifications_started=4,tree_verifications_completed=4,prefix_rows=6)
    fake['current_phase']='completed';fake['label_counts']={p:dict(started=2,completed=2) for p in ('numeric','trajectory')}
    joined.validate_optimization_report(dict(structural_optimization=fake,numeric={'labels':2},trajectory={'labels':2}));accepted.append('synthetic_optimization_proof_shape')
    rejected=[]
    cases=[('wrong_helper',['helper_sha256'],'0'*64),('wrong_jumps',['jumps_sha256'],'0'*64),
           ('changed_tol',['semantic_ATOL_RTOL'],[1e-7,1e-7]),('cached_result',['numeric_results_cached'],True),
           ('cached_validation',['tree_validation_cached'],True),('missing_recompute',['independent_numeric_recomputation_preserved'],False),
           ('incomplete_tree',['counts','tree_verifications_completed'],3),('missing_all_trees',['counts','tree_verifications_started'],0),
           ('changed_ast',['transformation','reverse_transform_full_AST_equals_original'],False),
           ('lost_assert',['transformation','candidate_assert_count'],11),
           ('unfinished_phase',['current_phase'],'numeric'),('invented_label_completion',['label_counts','numeric','completed'],1)]
    for name,path,value in cases:
        trial=copy.deepcopy(fake);obj=trial
        for key in path[:-1]:obj=obj[key]
        obj[path[-1]]=value
        try:joined.validate_optimization_report(dict(structural_optimization=trial,numeric={'labels':2},trajectory={'labels':2}))
        except AssertionError:rejected.append(name)
        else:raise AssertionError('wrong report accepted '+name)
    # Compile every new source without creating pyc files.
    for p in ENTRY.glob('*.py'):compile(p.read_bytes(),str(p),'exec',dont_inherit=True,optimize=0)
    baseline=json.loads((HERE/'candidate-source-materialization.json').read_bytes())
    for name,digest in baseline['original_files'].items():assert sha(SOURCE/name)==digest
    for name,record in baseline['candidate_files'].items():assert sha(ENTRY/name)==record['sha256']
    proof=dict(at=datetime.datetime.now().astimezone().isoformat(),entry_manifest_sha256=sha(manifest),
               actual_software_controls_passed=accepted,negative_controls_rejected=rejected,
               total_checks=len(accepted)+len(rejected),frozen_numeric_functions_called=False,
               model_called=False,real_database_opened=False,tree_constructed=False,
               source_files_changed=False,original30_per_report_assertions_preserved=True,
               remote_tasks_modified=False,network_contacted=False,candidate_is_not_admitted=True,
               Linux_qualification_complete=False,local_full0087_control_not_claimed=True)
    save(out/'result.json',proof);print(json.dumps(proof,indent=2))

if __name__=='__main__':main()
