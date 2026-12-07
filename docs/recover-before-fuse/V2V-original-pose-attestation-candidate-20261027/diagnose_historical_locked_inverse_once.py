"""Source-only diagnostic. Does not regenerate sidecars or qualify native metrics."""
import argparse, ast, contextlib, datetime, hashlib, io, json, os, platform, sys, time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def compare(a,b):
    assert a.shape==b.shape==(4,4) and np.isfinite(a).all() and np.isfinite(b).all()
    return {'exact':bool(np.array_equal(a,b)), 'max_abs_error':float(np.max(np.abs(a-b)))}
def selftest():
    a=np.eye(4); b=a.copy(); b[0,3]=np.nextafter(0.,1.)
    assert compare(a,a)['exact']
    assert not compare(a,b)['exact']
    for bad in (np.zeros((3,3)),np.full((4,4),np.nan)):
        try: compare(a,bad)
        except AssertionError: pass
        else: raise AssertionError('invalid fixture accepted')
    print(json.dumps({'software_checks':4,'real_frames':0}))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--selftest',action='store_true');ap.add_argument('--authorization');a=ap.parse_args()
    if a.selftest:return selftest()
    assert a.authorization, 'Explicit one-shot diagnostic authorization required'
    assert sys.version_info[:3]==(3,10,19) and np.__version__=='1.26.4'
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    assert str(Path(sys.prefix))=='/Volumes/Data/test/recover-before-fuse/runtimes/original-sidecar-evaluation-py310-20261028'
    authorization=json.loads(Path(a.authorization).read_bytes())
    assert authorization['approved'] is True and authorization['entry_sha256']==sha(__file__)
    assert authorization['scope']=='original1993_historical_locked_inverse_diagnostic_once'
    pins={
      'check_fixed_author_oneway_pose_namespace_fix_once.py':'9eb20c91117be74898c174ca4a77f8adf02a182cb764f604aa25723495a1fc6d',
      'original_pose_attestation.py':'e448da579d51af8800358f2c065ad6ca17f5b1607951236c575eafd98367136c',
      'source-pins.json':'32ff622ab1f40b2a036f2a3036d5f2f399acd22e1723ad0c18e1f5addadb7978',
      'recovered-original-sidecar-builder-20261011.py':'64bf0a67de5be2c3ea809491ac6252babf1c35c18cc9e9bc99d9d5ba087487f8',
      'fixed-author-oneway-original-pose-corrected-once.json':'4f0448790c952b9321332f9f6d5a4245647b40567d6e5ad9194a64806137fe5a'}
    for name,digest in pins.items():assert sha(P/name)==digest,name
    import check_fixed_author_oneway_pose_namespace_fix_once as original
    assert sha(original.AUTHOR)=='09a5b0f3ce37a95d9d084de2edb5ea2c72263da0cbe965344416e0cb04a89741'
    namespace={'np':np,'math':original.math};original.definitions(original.AUTHOR,{'x_to_world','x1_to_x2'},namespace)
    wrapper={'np':np,'math':original.math}
    assert sha(original.WRAPPER)=='062a896f1597c3257eafb321bcb625df2144690b52cdd92febf08252269ea7da'
    original.definitions(original.WRAPPER,{'numbers','rigid_transform'},wrapper)
    att=original.OriginalPoseAttestor(P/'source-pins.json',pins['source-pins.json'])
    claim=P/'historical-locked-inverse-attempt-consumed.json'
    with claim.open('x') as f:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'authorization_sha256':sha(a.authorization),'entry_sha256':sha(__file__)},f)
    start=time.monotonic(); rows=[]
    for k,source in att.forward.items():
        saved=att.require_record(att.records[k],contract=original.CONTRACT)
        direct=np.linalg.inv(source['source_to_world'])
        author=namespace['x1_to_x2'](np.eye(4),np.asarray(source['source_to_world'],dtype=np.float64))
        reject=False
        try:wrapper['rigid_transform'](saved.tolist())
        except ValueError:reject=True
        rows.append({'sequence_id':k[0],'frame_key':k[1],'direct_vs_saved':compare(direct,saved),'author_vs_direct':compare(author,direct),'author_vs_saved':compare(author,saved),'original_generic_gate_rejects':reject})
    assert len(rows)==1993 and att.recheck_sources()
    for name,digest in pins.items():assert sha(P/name)==digest,name
    config=io.StringIO()
    with contextlib.redirect_stdout(config):np.show_config()
    result={'at':datetime.datetime.now().astimezone().isoformat(),'frames':1993,'wall_seconds':time.monotonic()-start,'nonexact_counts':{key:sum(not r[key]['exact'] for r in rows) for key in ('direct_vs_saved','author_vs_direct','author_vs_saved')},'generic_rejects':sum(r['original_generic_gate_rejects'] for r in rows),'python':sys.version,'executable':sys.executable,'numpy':np.__version__,'platform':platform.platform(),'numpy_config':config.getvalue(),'existing_thread_environment':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},'source_pins':pins,'entry_sha256':sha(__file__),'frame_rows':rows,'source_matrices_modified':False,'tolerances_modified':False,'native_metrics_executed':False,'scientific_acceptance':False,'historical_runtime_reproduced':False}
    with (P/'historical-locked-inverse-result.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ('frame_rows','numpy_config','source_pins')}))
if __name__=='__main__':main()
