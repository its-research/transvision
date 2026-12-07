"""Exercise the exact generated installer on disposable local directories."""
import ast,base64,copy,ctypes,datetime,hashlib,json,pathlib,platform,tempfile,zlib
from build_restart_candidate import ROOT,BASE

def run():
    script=ROOT/'four-GPU-restart-candidate-bootstrap.py'
    tree=ast.parse(script.read_text())
    selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('sha','canonical','write','install_threaded_candidate') or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OPTIMIZATION' for t in n.targets)]
    ns={'Path':pathlib.Path,'json':json,'hashlib':hashlib,'zlib':zlib,'base64':base64}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(script),'exec'),ns)
    frozen=(BASE.parent/'transvision/models/event_track_v2x/recovery_off_tracking.py').read_bytes()
    plan=json.loads((ROOT/'four-GPU-restart-candidate-plan.json').read_text())
    plan['threaded_optimization']['threads_per_rank']=[4]*4
    results=[];compiled=None
    with tempfile.TemporaryDirectory(prefix='rbf-restart-install-') as tmp:
        for case in ('valid','wrong_original','existing_module','corrupt_payload','unselected_threads'):
            base=pathlib.Path(tmp)/case;target=base/'source/transvision/models/event_track_v2x';target.mkdir(parents=True)
            (target/'recovery_off_tracking.py').write_bytes(frozen if case!='wrong_original' else frozen+b'\n')
            if case=='existing_module':(target/'threaded_factors.py').write_text('preserve me')
            candidate=copy.deepcopy(plan);saved=copy.deepcopy(ns['OPTIMIZATION'])
            if case=='corrupt_payload':ns['OPTIMIZATION']['restricted_children.cpp']['data']=base64.b64encode(zlib.compress(b'bad')).decode()
            if case=='unselected_threads':candidate['threaded_optimization']['threads_per_rank']=None
            before={p.name:p.read_bytes() for p in target.iterdir()}
            try:
                try:ns['install_threaded_candidate'](base,candidate)
                except AssertionError:
                    assert case!='valid'
                    assert before=={p.name:p.read_bytes() for p in target.iterdir()},'rejected install modified source'
                    results.append({'case':case,'rejected_before_source_write':True})
                else:
                    assert case=='valid','invalid installation accepted'
                    compiled=json.loads((base/'threaded-source-manifest.json').read_text())
                    assert all(ns['sha'](target/k)==v for k,v in compiled['sources'].items())
                    assert ns['sha'](base/'threaded-restricted-children.so')==compiled['library_sha256']
                    library=ctypes.CDLL(str(base/'threaded-restricted-children.so'));assert library.restricted_children
                    results.append({'case':case,'source_hashes_match':True,'compiled_library_load_and_symbol_pass':True})
            finally:ns['OPTIMIZATION']=saved
    result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed':True,
            'candidate_bootstrap_sha256':ns['sha'](script),'platform':platform.platform(),'cases':results,
            'local_compiler':compiled['compiler'],'local_library_sha256':compiled['library_sha256'],
            'Linux_runtime_qualified':False,'GPU_replay_qualified':False,'live_sources_modified':False}
    (ROOT/'restart-source-install-local-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':run()
