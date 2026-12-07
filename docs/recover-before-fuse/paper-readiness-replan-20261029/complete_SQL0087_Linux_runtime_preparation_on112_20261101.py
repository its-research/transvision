"""Complete source preparation after a metadata-key error; no numeric attempt."""
from pathlib import Path
import subprocess,json,shlex,base64
P=Path(__file__).absolute().parent
original=json.loads((P/'fresh-SQL-row-cache-reuse-20261030/full0087-pair-preparation.json').read_bytes())
remote=r'''
from pathlib import Path
import sys,json,hashlib,base64,subprocess,ast,datetime
prep=json.load(sys.stdin);B=Path('/Volumes/Data/test/recover-before-fuse');root=Path('/home/lbin/rbf-approved-SQL0087-Linux-candidate-20261101');ns=root/'namespace';relative=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101');D=ns/relative
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
assert not (D/'full0087-pair-preparation.json').exists()
assert sha(D/'inputs/original0087.sqlite')=='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
legacy=ns/'local-workspace/transvision/docs/recover-before-fuse/independent-fresh-state-optimization-20261021/a100-replacement/optimized_fresh.py';oracle=ns/'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py'
checks={'oracle':oracle,'scoped_cache':D/'scoped_row_cache.py','reused_cache_source':legacy,'original_five_scope_receipt':D/'inputs/original_five_scope_receipt.json','historical_report':D/'inputs/historical_report.json','reader':D/'read_full0087_pair.py','pair_entry':D/'original-pair-entry.py'}
for k,q in checks.items():assert q.stat().st_size==prep['sources'][k]['bytes'] and sha(q)==prep['sources'][k]['sha256']
code=r"""
from pathlib import Path
import sys,json,os,importlib.metadata,numpy
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101');sys.path.insert(0,str(D))
from runtime_readonly import inspect_numpy_blas
pools=inspect_numpy_blas(numpy);assert len(pools)==1
print(json.dumps(dict(executable=sys.executable,version=sys.version,numpy_version=importlib.metadata.version('numpy'),NumPy_BLAS_getter=pools[0]['interfaces'][0]['symbol'],inherited_selected_environment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_THREAD_TIMEOUT','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']},pool=pools[0],BLAS_bytes=Path(pools[0]['path']).stat().st_size)))
"""
r=subprocess.run(['docker','run','--name','rbf-SQL0087-Linux-runtime-metadata-controls-v2-20261101','--gpus','all','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B)+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code],capture_output=True,text=True)
(root/'runtime-metadata-controls-v2.stderr.log').write_text(r.stderr);assert r.returncode==0,r.stderr
runtime=json.loads(r.stdout);pool=runtime.pop('pool');blas_bytes=runtime.pop('BLAS_bytes')
mapped={'database':D/'inputs/original0087.sqlite','oracle':oracle,'scoped_cache':D/'scoped_row_cache.py','reused_cache_source':legacy,'original_five_scope_receipt':D/'inputs/original_five_scope_receipt.json','historical_report':D/'inputs/historical_report.json','pair_entry':D/'full0087_pair_once.py','reader':D/'read_full0087_pair.py','original_pair_entry':D/'original-pair-entry.py','runtime_observer':D/'runtime_readonly.py'}
items={k:dict(path=str(B/q.relative_to(ns)),bytes=q.stat().st_size,sha256=sha(q)) for k,q in mapped.items()}
items['numpy_BLAS']=dict(path=pool['path'],bytes=blas_bytes,sha256=pool['sha256'])
newprep=dict(kind='full0087_fresh_SQL_pair_explicit_Linux_preparation_v1',sources=items,runtime=runtime,expected=prep['expected'],ATOL_RTOL=prep['ATOL_RTOL'],all_source_and_input_bytes_SHA_read_back=True,original_numeric_or_real_control_executed=False,existing_jobs_modified=False,new_resource_limits_or_GPU_masks=False,scope=prep['scope'],no_target_or_trajectory_rerun=True,historical_max_error_not_added_gate=True,scientific_acceptance=False,automatic_retry=False,original_Mac_preparation_retained=True,original_pair_entry_SHA256=prep['sources']['pair_entry']['sha256'],runtime_route_explicitly_changed_not_claimed_as_Mac=True)
pr=(json.dumps(newprep,indent=2)+'\n').encode();(D/'full0087-pair-preparation.json').write_bytes(pr)
oldtree=ast.parse((D/'original-pair-entry.py').read_bytes());nt=ast.parse((D/'full0087_pair_once.py').read_bytes())
def fn(t,n):return next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name==n)
def asserts(t):return [ast.dump(x,include_attributes=False) for x in ast.walk(t) if isinstance(x,ast.Assert)]
assert asserts(fn(oldtree,'child'))==asserts(fn(nt,'child'))
result=dict(at=datetime.datetime.now().astimezone().isoformat(),candidate_root=str(root),preparation_metadata_key_corrected='symbol not getter',previous_metadata_error_preserved=True,original_child_acceptance_assertions_AST_identical=True,original_verify_database_and_IO_cache_binding_call_preserved=True,original_reader_and_cache_source_bytes_unchanged=True,explicit_Linux_runtime=runtime,inherited_BLAS_observation=pool,original_database_reused_by_archive_SHA_and_member_SHA=True,new_database_copy_bytes=104509440,new_Mac_to112_database_transfer=False,paired_control_execution_attempts_consumed=0,original_Mac_runtime_not_masked=True,real_numeric_or_model_executed=False,source_files={k:v['sha256'] for k,v in items.items()},Linux_preparation_sha256=hashlib.sha256(pr).hexdigest(),complete_Linux_pair_preflight_still_required=True,entry_source_base64=base64.b64encode((D/'full0087_pair_once.py').read_bytes()).decode(),preparation_source_base64=base64.b64encode(pr).decode())
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(original),capture_output=True,text=True,timeout=60)
out=P/'SQL0087-Linux-port-candidate-20261101'
with (out/'runtime-metadata-completion-execution-v2.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
for name,key in [('full0087_pair_once.py','entry_source_base64'),('full0087-pair-preparation.json','preparation_source_base64')]:
 with (out/name).open('xb') as f:f.write(base64.b64decode(result.pop(key),validate=True))
with (out/'Linux-port-source-and-input-preparation.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
