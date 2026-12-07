"""Prepare an explicit Linux port of the unused fresh-state SQL control.
No numeric control, GPU mask, process/thread cap, task change or retry.
"""
from pathlib import Path
import subprocess,json,shlex,base64
P=Path(__file__).absolute().parent
O=P/'fresh-SQL-row-cache-reuse-20261030'
V=P/'V2V-unit6-Linux-independent-route-candidate-20261101'
original=json.loads((O/'full0087-pair-preparation.json').read_bytes())
sources={k:base64.b64encode(Path(v['path']).read_bytes()).decode() for k,v in original['sources'].items() if k not in ['database','numpy_BLAS']}
sources['Linux_runtime_readonly']=base64.b64encode((V/'runtime_readonly.py').read_bytes()).decode()
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,subprocess,shutil,tarfile,datetime
p=json.load(sys.stdin);B=Path('/Volumes/Data/test/recover-before-fuse');relative=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101')
root=Path('/home/lbin/rbf-approved-SQL0087-Linux-candidate-20261101');assert not root.exists();root.mkdir();ns=root/'namespace';D=ns/relative;D.mkdir(parents=True);(D/'inputs').mkdir()
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
prep=p['original_preparation'];raws={k:base64.b64decode(v,validate=True) for k,v in p['sources'].items()}
for k,raw in raws.items():
 if k=='Linux_runtime_readonly':continue
 assert len(raw)==prep['sources'][k]['bytes'] and hashlib.sha256(raw).hexdigest()==prep['sources'][k]['sha256']
source=raws['pair_entry'].decode();oldtree=ast.parse(source)
def replace(a,b):
 global source
 assert source.count(a)==1,(a,source.count(a));source=source.replace(a,b)
replace("OUTPUT = P / 'full0087-pair-once-output'", "OUTPUT = Path('/Volumes/Data/test/recover-before-fuse/teacher3407-SQL0087-Linux-output-20261101/once')")
start=source.index('def observed_thread_pools(prep):');end=source.index('\ndef child(',start)
source=source[:start]+"""def observed_thread_pools(prep):
    import numpy
    from runtime_readonly import inspect_numpy_blas
    pools=inspect_numpy_blas(numpy)
    return [dict(path=r['path'],sha256=r['sha256'],configured_threads=r['interfaces'][0]['threads'],RTLD_NOLOAD=r['RTLD_NOLOAD']) for r in pools]

"""+source[end:]
start=source.index("    pressure = subprocess.check_output(['/usr/bin/memory_pressure'")
end=source.index('    OUTPUT.mkdir()',start)
source=source[:start]+"""    assert sys.platform=='linux'
    mem_available=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
    assert mem_available>8*1024**3 and shutil.disk_usage(OUTPUT.parent).free>1024**3
    pressure='Linux MemAvailable_bytes='+str(mem_available)
"""+source[end:]
replace("disk_free_bytes=shutil.disk_usage(P).free", "disk_free_bytes=shutil.disk_usage(OUTPUT.parent).free")
replace("process_lifetime_peak_RSS_bytes_not_arm_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss", "process_lifetime_peak_RSS_bytes_not_arm_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024")
replace("benchmark_environment='contended_current_Mac_not_formal_three_repeat_resource_measurement'", "benchmark_environment='Linux_observed_inherited_resources_not_formal_three_repeat_resource_measurement'")
new=source.encode();compile(new,'full0087_pair_once.py','exec');nt=ast.parse(new)
def fn(t,name):return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name)
def asserts(t):return [ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Assert)]
assert asserts(fn(oldtree,'child'))==asserts(fn(nt,'child'))
for n in ['checked_preparation','validate_grant','write','now']:assert ast.dump(fn(oldtree,n),include_attributes=False)==ast.dump(fn(nt,n),include_attributes=False)
def numeric_calls(t):return [ast.dump(n,include_attributes=False) for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['verify_database','bind_original_kernel_io']]
assert numeric_calls(oldtree)==numeric_calls(nt)
(D/'full0087_pair_once.py').write_bytes(new);(D/'read_full0087_pair.py').write_bytes(raws['reader']);(D/'scoped_row_cache.py').write_bytes(raws['scoped_cache']);(D/'runtime_readonly.py').write_bytes(raws['Linux_runtime_readonly'])
# Original module classes resolve the legacy raw-row cache at its canonical location.
legacy=ns/'local-workspace/transvision/docs/recover-before-fuse/independent-fresh-state-optimization-20261021/a100-replacement/optimized_fresh.py';legacy.parent.mkdir(parents=True);legacy.write_bytes(raws['reused_cache_source'])
oracle=ns/'source-freezes/rbf-independent-fresh-branch-state-v3-normalized-admission-20261001/oracle.py';oracle.parent.mkdir(parents=True);oracle.write_bytes(raws['oracle'])
for k in ['original_five_scope_receipt','historical_report']:(D/'inputs'/(k+'.json')).write_bytes(raws[k])
(D/'original-pair-entry.py').write_bytes(raws['pair_entry']);(D/'original-preparation-entry.py').write_bytes(raws['preparation_entry'])
# Reuse the already-verified112 archive; no new cross-host database transfer.
archive=Path('/home/lbin/rbf-teacher-numeric0087-prepared-20261027T1310/archives/832a23d19dec4ddab3aa07963e5f6b27/replay-rank3-sequence0087.tar.gz')
assert archive.stat().st_size==38252385 and sha(archive)=='74e32853cf9510d958461b2793e19df98881b9daf261d961843b0d78f4799c36'
assert shutil.disk_usage(root).free>104509440+8*1024**3
db=D/'inputs/original0087.sqlite'
with tarfile.open(archive) as tar:
 member=tar.getmember('rank-3/0087/sequence-0.sqlite');assert member.isfile() and member.size==104509440
 with tar.extractfile(member) as src,db.open('xb') as dst:shutil.copyfileobj(src,dst,1024**2)
assert sha(db)=='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
code=r"""
from pathlib import Path
import sys,json,os,importlib.metadata,hashlib
import numpy
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101');sys.path.insert(0,str(D))
from runtime_readonly import inspect_numpy_blas
pools=inspect_numpy_blas(numpy);assert len(pools)==1
print(json.dumps(dict(executable=sys.executable,version=sys.version,numpy_version=importlib.metadata.version('numpy'),NumPy_BLAS_getter=pools[0]['interfaces'][0]['getter'],inherited_selected_environment={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_THREAD_TIMEOUT','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']},pool=pools[0],BLAS_bytes=Path(pools[0]['path']).stat().st_size)))
"""
r=subprocess.run(['docker','run','--name','rbf-SQL0087-Linux-runtime-observation-20261101','--gpus','all','--read-only','--mount','type=bind,src='+str(ns)+',dst='+str(B)+',readonly','--entrypoint','python',image,'-B','-c',code],capture_output=True,text=True)
(root/'runtime-observation.stderr.log').write_text(r.stderr);assert r.returncode==0,r.stderr
runtime=json.loads(r.stdout);pool=runtime.pop('pool');BLAS_bytes=runtime.pop('BLAS_bytes')
mapped={'database':D/'inputs/original0087.sqlite','oracle':oracle,'scoped_cache':D/'scoped_row_cache.py','reused_cache_source':legacy,'original_five_scope_receipt':D/'inputs/original_five_scope_receipt.json','historical_report':D/'inputs/historical_report.json','pair_entry':D/'full0087_pair_once.py','reader':D/'read_full0087_pair.py','original_pair_entry':D/'original-pair-entry.py','runtime_observer':D/'runtime_readonly.py'}
items={k:dict(path=str(B/q.relative_to(ns)),bytes=q.stat().st_size,sha256=sha(q)) for k,q in mapped.items()}
items['numpy_BLAS']=dict(path=pool['path'],bytes=BLAS_bytes,sha256=pool['sha256'])
newprep=dict(kind='full0087_fresh_SQL_pair_explicit_Linux_preparation_v1',sources=items,runtime=runtime,expected=prep['expected'],ATOL_RTOL=prep['ATOL_RTOL'],all_source_and_input_bytes_SHA_read_back=True,original_numeric_or_real_control_executed=False,existing_jobs_modified=False,new_resource_limits_or_GPU_masks=False,scope=prep['scope'],no_target_or_trajectory_rerun=True,historical_max_error_not_added_gate=True,scientific_acceptance=False,automatic_retry=False,original_Mac_preparation_retained=True,original_pair_entry_SHA256=prep['sources']['pair_entry']['sha256'],runtime_route_explicitly_changed_not_claimed_as_Mac=True)
pr=(json.dumps(newprep,indent=2)+'\n').encode();(D/'full0087-pair-preparation.json').write_bytes(pr)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),candidate_root=str(root),original_child_acceptance_assertions_AST_identical=True,original_verify_database_and_IO_cache_binding_call_AST_identical=True,original_reader_and_cache_source_bytes_unchanged=True,explicit_Linux_runtime=runtime,inherited_BLAS_observation=pool,original_database_reused_by_archive_SHA_and_member_SHA=True,new_database_copy_bytes=104509440,new_Mac_to112_database_transfer=False,paired_control_execution_attempts_consumed=0,original_Mac_runtime_not_masked=True,real_numeric_or_model_executed=False,source_files={k:v['sha256'] for k,v in items.items()},Linux_preparation_sha256=hashlib.sha256(pr).hexdigest(),complete_Linux_pair_preflight_still_required=True,entry_source_base64=base64.b64encode(new).decode(),preparation_source_base64=base64.b64encode(pr).decode())
print(json.dumps(result))
'''
payload=dict(original_preparation=original,sources=sources)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
out=P/'SQL0087-Linux-port-candidate-20261101';out.mkdir()
with (out/'source-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
for name,key in [('full0087_pair_once.py','entry_source_base64'),('full0087-pair-preparation.json','preparation_source_base64')]:
 with (out/name).open('xb') as f:f.write(base64.b64decode(result.pop(key),validate=True))
with (out/'Linux-port-source-and-input-preparation.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
