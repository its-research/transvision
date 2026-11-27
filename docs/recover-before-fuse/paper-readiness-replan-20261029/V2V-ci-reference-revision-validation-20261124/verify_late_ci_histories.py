"""Examine every intermediate frozen CI in the late histories of a bound historical control.

A reconciled charge census supplies the independently counted history lengths.
Any trigger requires recursive candidate replay for the affected unit.
"""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import tarfile


ROOT = Path(__file__).resolve().parent
MODULES = Path('transvision/models/event_track_v2x')
MANIFEST_SHA = 'dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
BINDING_SHA = '583100247c4078ec6f4a2c050cfc8909ec094637b0462f21cb7f99c61c70ac77'
HELPER_SHA = 'e6861e47a342b8b74fe5a09313b19bb198db7c911016313396691bef3f34f24b'
PLAN_SHA = '49cc0fbb56649c3be797a59e07fcfa0af4a172329940aa1a64fd5d5599849ce5'
RUNTIME_FILES = ('arrays','fusion','tracking_v2','prediction_features','persistent_forest',
                 'recoverable_states','persistent_component_store','exclusive_completion_tracking',
                 'exclusive_paper_runtime','paper_runtime_selection','persistent_component_tracking')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_sources(runtime):
    bindings_path=ROOT/'historical-runtime-source-bindings.json'
    assert checksum(bindings_path)==BINDING_SHA and checksum(ROOT/'validation-plan.json')==PLAN_SHA
    assert checksum(ROOT/'verify_revision_samples.py')==HELPER_SHA
    bindings=json.loads(bindings_path.read_bytes())
    bundle=bindings['registered_bytes_bundle']
    path=ROOT/bundle['path']
    assert path.stat().st_size==bundle['bytes'] and checksum(path)==bundle['sha256']
    with tarfile.open(path) as tar:
        raw=tar.extractfile('actual-runtime-manifest.json').read()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST_SHA==bindings['actual_runtime_manifest_sha256']
    manifest=json.loads(raw)['sources']
    for module in RUNTIME_FILES:
        name=MODULES/(module+'.py')
        pin=manifest[str(name)]
        assert (runtime/name).stat().st_size==pin['bytes'] and checksum(runtime/name)==pin['sha256']
    plan=json.loads((ROOT/'validation-plan.json').read_bytes())
    for name,pin in plan['candidate_sources'].items():
        assert checksum(ROOT/name)==pin['sha256']
    assert checksum(ROOT/'runtime_readonly.py')=='ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a'
    return bindings


def late_handles(db, component):
    assert type(component) is int and component > 0
    ns=f'pc{component}_'
    # SQL compares the same three values lexicographically as the production list comparison.
    return db.execute(f"""SELECT s.h,s.payload FROM {ns}states s JOIN {ns}prefixes p ON p.h=s.h
        JOIN {ns}states prev ON prev.h=p.previous_root JOIN {ns}observations o ON o.i=p.depth-1
        WHERE (o.state_us,o.source,o.node_id) <= (
            json_extract(CAST(prev.payload AS TEXT),'$.last_order[0]'),
            json_extract(CAST(prev.payload AS TEXT),'$.last_order[1]'),
            json_extract(CAST(prev.payload AS TEXT),'$.last_order[2]'))
        ORDER BY p.depth,s.h""")


def ordered_history(db, component, handle):
    assert type(component) is int and component>0
    ns=f'pc{component}_'
    rows=db.execute(f"""WITH RECURSIVE chain(h,previous_root,depth,root) AS (
        SELECT h,previous_root,depth,root FROM {ns}prefixes WHERE h=?
        UNION ALL SELECT p.h,p.previous_root,p.depth,p.root FROM {ns}prefixes p
          JOIN chain c ON p.h=c.previous_root AND p.depth<c.depth AND p.root=c.root)
        SELECT c.h,c.previous_root,o.state_us,o.source,o.node_id,o.raw FROM chain c
        LEFT JOIN {ns}observations o ON o.i=c.depth-1 ORDER BY o.state_us,o.source,o.node_id""",(handle,))
    result=[]
    handles=set()
    parents=set()
    firsts=0
    previous_order=None
    for child,parent,stamp,source,node,data in rows:
        assert child not in handles and data is not None
        handles.add(child)
        firsts += parent is None
        if parent is not None:parents.add(parent)
        raw=json.loads(data)
        order=(stamp,source,node)
        assert order==(raw['state_us'],raw['node']['source_id'],raw['node']['node_id'])
        assert previous_order is None or previous_order<order
        previous_order=order
        result.append(raw)
    assert len(result)>1 and firsts==1 and parents==handles-{handle}
    return result


def load_math(runtime):
    import numpy as np
    import scipy
    assert np.__version__=='1.26.4' and scipy.__version__=='1.14.1'
    from runtime_readonly import inspect_numpy_blas
    from verify_revision_samples import load_functions,load_frozen_fusion
    blas=inspect_numpy_blas(np)
    assert all(x['threads']==1 for b in blas for x in b['interfaces'])
    math_env={'np':np,'covariance_intersection':load_frozen_fusion(runtime)}
    load_functions(runtime/MODULES/'prediction_features.py',['wrap_angle'],math_env)
    load_functions(runtime/MODULES/'tracking_v2.py',['ci','propagate'],math_env)
    load_functions(ROOT/'positive_candidate.py',['log_ci'],math_env)
    load_functions(ROOT/'ci-control.py',['fit'],math_env)
    return math_env,blas


def linear_qr(np, a, A, b, B, weight):
    aligned=b.copy()
    aligned[6]=a[6]+((b[6]-a[6]+np.pi)%(2*np.pi)-np.pi)
    eye=np.eye(9)
    left=math.sqrt(weight)*np.linalg.solve(np.linalg.cholesky(A),eye)
    right=math.sqrt(1.-weight)*np.linalg.solve(np.linalg.cholesky(B),eye)
    q,r=np.linalg.qr(np.vstack((left,right)),mode='reduced')
    m=np.linalg.solve(r,q.T@np.concatenate((left@a,right@aligned)))
    z=np.linalg.solve(r,eye)
    m[6]=(m[6]+np.pi)%(2*np.pi)-np.pi
    return m,z@z.T


def witness_controls(path,env):
    plan=json.loads((ROOT/'validation-plan.json').read_bytes())
    assert checksum(path)==plan['witness_bundle']['sha256']
    selected={}
    with tarfile.open(path) as ar:
        manifest=json.load(ar.extractfile('manifest.json'))
        for key in ('unit34-event47-fusion-log','unit43-frozen-first-invalid-CI.json'):
            ref,=[r for r in manifest['registered_readbacks'] if r['key']==key]
            body=ar.extractfile(ref['path']).read()
            assert len(body)==ref['bytes'] and hashlib.sha256(body).hexdigest()==ref['sha256']
            if key.startswith('unit34'):
                selected[34],=[x['state_guard_fusion_inputs'] for x in map(json.loads,body.splitlines()) if 'state_guard_fusion_inputs' in x]
            else:
                selected[43]=json.loads(body)
    np=env['np']
    checked={}
    for unit,r in selected.items():
        a,A,b,B=(np.array(r[k],dtype=np.float64) for k in ('left_mean','left_covariance','right_mean','right_covariance'))
        w=r['weight'];assert w==.5
        gm,gS=env['ci'](a,A,b,B,w)
        m,S=linear_qr(np,a,A,b,B,w)
        np.testing.assert_allclose(gm,m,atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(gS,S,atol=1e-8,rtol=1e-8)
        assert m[3]<0 and np.array_equal(m[3:6]<=0,gm[3:6]<=0)
        np.testing.assert_allclose(m[3:6],r['result_mean'][3:6],atol=1e-8,rtol=1e-8)
        equal_mean,equal_cov=linear_qr(np,a,A,a,A,w)
        expected=a.copy();expected[6]=env['wrap_angle'](expected[6])
        np.testing.assert_allclose(equal_mean,expected,atol=1e-8,rtol=1e-8)
        np.testing.assert_allclose(equal_cov,A,atol=1e-8,rtol=1e-8)
        assert np.all(equal_mean[3:6]>0)
        checked[str(unit)]=dict(linear_QR_length=float(m[3]),matches_frozen_full_mean_and_covariance=True,
                                positive_equal_input_control=True)
    assert set(checked)=={'34','43'}
    return checked


def replay_one(history, stored, config, math_env, observe):
    np=math_env['np']
    prev=history[0]
    mean=np.asarray(prev['mean'],dtype=np.float64)
    cov=np.asarray(prev['covariance'],dtype=np.float64)
    assert mean.shape==(9,) and cov.shape==(9,9) and np.isfinite(mean).all() and np.all(mean[3:6]>0)
    for index,row in enumerate(history[1:],1):
        a,A=math_env['propagate'](mean,cov,(row['state_us']-prev['state_us'])/1e6,config['process_noise'])
        b=np.asarray(row['mean'],dtype=np.float64)
        B=np.asarray(row['covariance'],dtype=np.float64)
        assert np.isfinite(b).all() and np.all(b[3:6]>0)
        w=config['ci_weight']
        mean,cov=math_env['ci'](a,A,b,B,w)
        assert mean.shape==(9,) and cov.shape==(9,9) and np.isfinite(mean).all() and np.isfinite(cov).all()
        reference,reference_cov=linear_qr(np,a,A,b,B,w)
        if (not np.array_equal(mean[3:6]<=0,reference[3:6]<=0) or
                not np.allclose(mean,reference,atol=1e-8,rtol=1e-8) or
                not np.allclose(cov,reference_cov,atol=1e-8,rtol=1e-8)):
            raise ArithmeticError(f"Frozen and independent CI differ at step {index}, node {row['node']['node_id']}, "
                                  f"dimensions {mean[3:6].tolist()} versus {reference[3:6].tolist()}")
        if np.any(mean[3:6]<=0):
            info=dict(step=index,observation=row['node']['node_id'],frozen_dimensions=mean[3:6].tolist(),
                      both_inputs_positive=bool(np.all(a[3:6]>0)))
            if info['both_inputs_positive']:
                aligned=b.copy()
                aligned[6]=a[6]+float(math_env['wrap_angle'](b[6]-a[6]))
                m,S=math_env['log_ci'](a,A,aligned,B,w)
                ref,T=math_env['fit'](a,A,aligned,B,w)
                np.testing.assert_allclose(m,ref,atol=1e-8,rtol=1e-8)
                np.testing.assert_allclose(S,T,atol=1e-8,rtol=1e-8)
                assert np.all(m[3:6]>0) and np.isfinite(m).all() and np.isfinite(S).all()
                np.linalg.cholesky(S)
                info['candidate_dimensions']=m[3:6].tolist()
                info['candidate_matches_independent_QR']=True
            observe(info)
        prev=row
    max_mean=max_cov=0.
    exact=True
    for idx,(computed,key) in enumerate(((mean,'mean'),(cov,'covariance'))):
        saved=np.array(stored[key],dtype=np.float64)
        assert saved.shape==computed.shape and np.isfinite(saved).all()
        np.testing.assert_allclose(computed,saved,atol=1e-8,rtol=1e-8)
        diff=float(np.max(np.abs(computed-saved)))
        if idx==0:max_mean=diff
        else:max_cov=diff
        exact=exact and computed.tobytes(order='C')==saved.tobytes(order='C')
    assert np.all(np.array(stored['mean'])[3:6]>0)
    return max_mean,max_cov,exact


def scan(db, census, math_env):
    meta={k:json.loads(v) for k,v in db.execute("SELECT k,v FROM meta WHERE k IN ('schema','state','config')")}
    assert meta['schema']=='persistent_exclusive_completion_component_identity_v1'
    config=meta['config']['state']
    assert config['ci_weight']==.5 and config['process_noise']==.1
    assert meta['state']['events']==census['events']
    catalog={x[0] for x in db.execute('SELECT component FROM component_catalog')}
    assert len(census['by_component'])==len(catalog) and {r['component'] for r in census['by_component']}==catalog
    totals=Counter(); witnesses=[];max_mean=max_cov=0.
    for component in census['by_component']:
        c=component['component']
        assert component['work_counts_agree'] is True
        histories=steps=0
        for h,blob in late_handles(db,c):
            histories+=1
            history=ordered_history(db,c,h)
            steps+=len(history)
            def observe(info):
                totals['nonpositive_intermediates']+=1
                if 'candidate_matches_independent_QR' in info:
                    totals['positive_input_triggers_checked_with_QR']+=1
                if len(witnesses)<12:
                    witnesses.append(dict(component=c,handle=h,**info))
            try:
                mm,mc,exact=replay_one(history,json.loads(blob),config,math_env,observe)
            except (ArithmeticError,AssertionError,ValueError) as exc:
                raise ValueError(f"Late history failed at component {c}, handle {h}: {exc}") from exc
            totals['non_bitwise_final_states']+=int(not exact)
            max_mean=max(max_mean,mm)
            max_cov=max(max_cov,mc)
        assert histories==component['late_histories'] and steps==component['late_history_steps']
        totals.update(late_histories=histories,late_history_steps=steps,intermediate_CI_calls=steps-histories)
    assert totals['late_histories']==census['totals']['late_histories']
    assert totals['late_history_steps']==census['totals']['late_history_steps']
    return dict(late_histories=totals['late_histories'],intermediate_CI_calls=totals['intermediate_CI_calls'],
                nonpositive_intermediates=totals['nonpositive_intermediates'],sampled_trigger_witnesses=witnesses,
                triggers_checked_with_independent_QR=totals['positive_input_triggers_checked_with_QR'],
                final_states_differing_at_bit_level=totals['non_bitwise_final_states'],
                max_abs_mean_error=max_mean,max_abs_covariance_error=max_cov)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runtime-root',type=Path,required=True)
    p.add_argument('--census',type=Path)
    p.add_argument('--census-sha256')
    p.add_argument('--database',type=Path)
    p.add_argument('--witness',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--check-package',action='store_true')
    args=p.parse_args()
    if not __debug__:raise ValueError('Assertions must be enabled')
    bindings=validate_sources(args.runtime_root)
    if args.check_package:
        print('Frozen package verified for',len(bindings['same_sequence_historical_controls']),'historical controls')
        return
    if sys.platform!='linux' or not all((args.census,args.census_sha256,args.database,args.witness,args.output)):
        p.error('Numerical replay requires Linux, the registered census and witnesses, and the bound database')
    assert checksum(args.census)==args.census_sha256
    data=json.loads(gzip.decompress(args.census.read_bytes()))
    census=data['census']
    assert census['component_counts_reconciled'] is True and census['bindings_sha256']==BINDING_SHA
    assert census['unit'] in bindings['same_sequence_historical_controls']
    row,=[r for r in bindings['source_bound_units'] if r['unit']==census['unit']]
    assert row['task']==census['producer'] and row['registered_db']==census['registered_db'] and row['archive']==data['archive']
    assert row['case']['events']==census['events'] and census['observations']==row['case']['expected_original_factor_rows']
    file=args.database.resolve(strict=True)
    assert all(not Path(str(file)+s).exists() for s in ('-wal','-shm','-journal'))
    assert file.stat().st_size==row['registered_db']['bytes'] and checksum(file)==row['registered_db']['sha256']
    env,blas=load_math(args.runtime_root)
    controls=witness_controls(args.witness,env)
    with closing(sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        result=scan(db,census,env)
    assert checksum(file)==row['registered_db']['sha256']
    result.update(unit=census['unit'],database=row['registered_db'],census_sha256=args.census_sha256,
                  runtime_manifest_sha256=MANIFEST_SHA,blas=blas,witness_controls=controls,
                  scope='Every retained late root history reconciled to committed work',
                  complete_candidate_trajectory_replayed=False,full_unit_acceptance=False,all81_consistency_proven=False)
    with args.output.open('x') as dst:
        json.dump(result,dst,indent=2,sort_keys=True,allow_nan=False)
        dst.write('\n')
    print(json.dumps({k:result[k] for k in ('unit','late_histories','intermediate_CI_calls','nonpositive_intermediates')}))

if __name__=='__main__':
    main()

