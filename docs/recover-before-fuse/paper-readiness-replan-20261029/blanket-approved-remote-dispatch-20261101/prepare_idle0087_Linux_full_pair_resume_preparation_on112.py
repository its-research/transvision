"""Prepare existing approved full0087 idle-wait control on112; do not run pair."""
from pathlib import Path
import json,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent;C=P/'teacher-idle-wait-full0087-control-20261030';B=Path('/Volumes/Data/test/recover-before-fuse')
files={'entry':C/'compare_once.py','reader':C/'independent_readback.py','policy':C/'summary_contract.py','readback':B/'teacher3407-hotpath-gpu4-7-20261023/report-name-fix/reuse-report-fix/sealed-sequence-readback/sequence0087/full-sequence-byte-readback.json','authority':P/'current-pending-requests-blanket-human-approval-20261101.json'}
code=r'''
from pathlib import Path
import json,sys,hashlib,ast,os,shutil,datetime,subprocess
p=json.load(sys.stdin);sha=lambda raw:hashlib.sha256(raw.encode() if isinstance(raw,str) else raw).hexdigest()
assert sha(p['entry'])=='c4323a55dca5014d636dfefd84d941c4d9755168818eec22a900c20f45e3bc85'
assert sha(p['reader'])=='8b3a62c4dfc219d97a8d35c259d7aff43a4c29bb28da93c6a8f9d1df82efdc4e'
assert sha(p['policy'])=='82ba3253ffd33ead3b80389b208debdfb4c4f787336ead4a74e3876c2df6175f'
auth=json.loads(p['authority']);assert 'teacher3407_idle_wait_full0087_control' in auth['approved_existing_request_ids'] and auth['new_failure_not_automatically_retried']
root=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102');assert not (root/'preparation.json').exists()
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert shutil.disk_usage(root.parent).free>2*1024**3
B=Path('/Volumes/Data/test/recover-before-fuse');prior=Path('/home/lbin/rbf-teacher3407-final-sixscope-namespace-20261101');raw=(prior/'source-inventory.json').read_bytes();assert sha(raw)=='891f8ce5427f87f60f43ae507bbbc1a4ff194fff0d66e224e41737da3c33bb5b';inventory=json.loads(raw)
root.mkdir(exist_ok=True);ns=root/'namespace';ns.mkdir(exist_ok=True);(root/'work').mkdir(exist_ok=True)
for rel,spec in inventory.items():
 src=prior/'namespace'/rel;assert src.is_file() and not src.is_symlink() and sha(src.read_bytes())==spec['sha256']
 dst=ns/rel;dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():assert dst.stat().st_ino==src.stat().st_ino and dst.stat().st_dev==src.stat().st_dev
 else:os.link(src,dst)
old={'__name__':'original_definitions_only','__file__':str(B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher-idle-wait-full0087-control-20261030/compare_once.py')};exec(compile(p['entry'],'old.py','exec'),old)
extra=Path('/home/lbin/rbf-teacher-numeric0087-prepared-20261027T1310/output/runtime/independent-storage-v2')
for path,pin in old['PINS'].items():
 if '.dylib' in str(path):continue
 dst=ns/path.relative_to(B)
 if dst.is_file():assert sha(dst.read_bytes())==pin;continue
 choices=[prior/'namespace'/r for r,s in inventory.items() if s['sha256']==pin]
 if not choices:choices=[q for q in extra.glob('*.py') if sha(q.read_bytes())==pin]
 assert choices,str(path)
 src=choices[0];assert sha(src.read_bytes())==pin;dst.parent.mkdir(parents=True,exist_ok=True);os.link(src,dst)
archive=Path('/home/lbin/rbf-teacher-numeric0087-prepared-20261027T1310/archives/832a23d19dec4ddab3aa07963e5f6b27/replay-rank3-sequence0087.tar.gz');assert sha(archive.read_bytes())==old['ARCHIVE_SHA'] and archive.stat().st_size==38252385
arc=ns/old['ARCHIVE'].relative_to(B);arc.parent.mkdir(parents=True,exist_ok=True)
if arc.exists():assert sha(arc.read_bytes())==old['ARCHIVE_SHA']
else:os.link(archive,arc)
readback=json.loads(p['readback']);assert readback['archive_sha256']==old['ARCHIVE_SHA'] and readback['all_members_verified']
rb=ns/old['READBACK'].relative_to(B)
if rb.exists():assert sha(rb.read_bytes())==sha(p['readback'])
else:rb.write_text(p['readback'])
logical=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/idle0087-Linux-full-pair-candidate-20261102';folder=ns/logical.relative_to(B);folder.mkdir()
entry=p['entry'];replacements=[("SITE/'numpy/.dylibs/libopenblas64_.0.dylib'","Path('/usr/local/lib/python3.12/dist-packages/numpy.libs/libopenblas64_p-r0-0cf96a72.3.23.dev.so')"),("SITE/'scipy/.dylibs/libopenblas.0.dylib'","Path('/usr/local/lib/python3.12/dist-packages/scipy.libs/libscipy_openblas-c128ec02.so')"),('openblas_get_num_threads\'','scipy_openblas_get_num_threads\''),('V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/scipy/.dylibs/libopenblas.0.dylib','UNUSED_MAC_SCIPY_PATH'),('V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/numpy/.dylibs/libopenblas64_.0.dylib','UNUSED_MAC_NUMPY_PATH')]
# Replace the two registered platform-specific library entries explicitly, never fake their old hashes.
entry=entry.replace("(SITE/'numpy/.dylibs/libopenblas64_.0.dylib','openblas_get_num_threads64_')","(Path('/usr/local/lib/python3.12/dist-packages/numpy.libs/libopenblas64_p-r0-0cf96a72.3.23.dev.so'),'openblas_get_num_threads64_')").replace("(SITE/'scipy/.dylibs/libopenblas.0.dylib','openblas_get_num_threads')","(Path('/usr/local/lib/python3.12/dist-packages/scipy.libs/libscipy_openblas-c128ec02.so'),'scipy_openblas_get_num_threads')")
entry=entry.replace('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/scipy/.dylibs/libopenblas.0.dylib','/usr/local/lib/python3.12/dist-packages/scipy.libs/libscipy_openblas-c128ec02.so').replace('1be5c2040a97a276c90742470ce0f76073000d3a8cab4c9ed4d62c73cfcef304','95121ba2173f1838ca08d988af0cc03a4959d50d9f8adea42d10d8fe8f3be61d').replace('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/lib/python3.12/site-packages/numpy/.dylibs/libopenblas64_.0.dylib','/usr/local/lib/python3.12/dist-packages/numpy.libs/libopenblas64_p-r0-0cf96a72.3.23.dev.so').replace('dde2b735d01caa531885115ea853b5a4172b935167b95a1acb2a10243e0d97e7','9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5')
entry=entry.replace('teacher3407_full0087_idle_wait_local_once','teacher3407_full0087_idle_wait_Linux_once').replace('approved once local full0087 idle-wait paired qualification','approved once Linux full0087 idle-wait paired qualification').replace('source_publication=False, remote_execution=False','source_publication=False, remote_execution=True')
a=entry.index("    pressure = subprocess.run(['memory_pressure'");b=entry.index('    assert shutil.disk_usage',a)
entry=entry[:a]+"""    assert sys.platform == 'linux'
    mem = {s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
    assert mem['MemAvailable'] > 8*1024**3 and mem['MemAvailable']/mem['MemTotal'] >= 0.30
    pressure = 'Linux MemAvailable/total=' + str(mem['MemAvailable']) + '/' + str(mem['MemTotal'])
"""+entry[b:]
oldtree=ast.parse(p['entry']);newtree=ast.parse(entry)
def fn(tree,name):return next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
class Alias(ast.NodeTransformer):
 def visit_Constant(self,n):
  if n.value=='teacher3407_full0087_idle_wait_local_once':n.value='teacher3407_full0087_idle_wait_Linux_once'
  return n
for name in ['now','sha','save','emit','sources','load','Counters','blas_runtime','observed_functions','run_arm','collect','main']:
 assert ast.dump(Alias().visit(fn(oldtree,name)),include_attributes=False)==ast.dump(fn(newtree,name),include_attributes=False),name
(folder/'compare_once.py').write_text(entry);(folder/'summary_contract.py').write_text(p['policy'])
reader=p['reader'].replace('c4323a55dca5014d636dfefd84d941c4d9755168818eec22a900c20f45e3bc85',sha(entry)).replace('teacher3407_full0087_idle_wait_local_once','teacher3407_full0087_idle_wait_Linux_once').replace('approved once local full0087 idle-wait paired qualification','approved once Linux full0087 idle-wait paired qualification').replace("assert not attempt['source_publication'] and not attempt['remote_execution']","assert not attempt['source_publication'] and attempt['remote_execution']")
compile(reader,'reader.py','exec');(folder/'independent_readback.py').write_text(reader)
out=B/'idle0087-Linux-pair-work-20261102/once';(ns/'idle0087-Linux-pair-work-20261102').mkdir()
grant={'approved':True,'scope':'teacher3407_full0087_idle_wait_Linux_once','entry_sha256':sha(entry),'output':str(out),'authorization_kind':'existing_explicit_request_Linux_port_same_once_slot','parent_request_id':'teacher3407_idle_wait_full0087_control','parent_authorization_SHA256':sha(p['authority']),'direct_human_reply':auth['direct_human_reply'],'same_original_execution_count':1,'automatic_retry':False,'no_new_CPU_RAM_thread_affinity_limits':True,'GPU_mask_added':False,'new_full_pair_attempt_consumed':False}
(folder/'direct-human-full0087-idle-wait-once.json').write_text(json.dumps(grant,indent=2)+'\n')
preflight="""from pathlib import Path
import sys,json,importlib.util
f=Path('/prepare/compare_once.py');spec=importlib.util.spec_from_file_location('original_pair_Linux_port_source_preflight',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ref=m.sources();t=m.load('source_preflight_trajectory',m.SOURCE/'trajectory.py');runtime=m.blas_runtime();assert len(runtime['libraries'])==2
assert runtime['idle_wait'] is None
assert all(x['configured_threads']==16 for x in runtime['libraries'])
assert ref['events']==20 and ref['numeric']['labels']==ref['trajectory']['labels']==17307
print(json.dumps({'source_pins_and_original_reference_passed':True,'original_numeric_and_trajectory_modules_imported':True,'BLAS_runtime':runtime,'numeric_or_model_executed':False,'pair_attempt_consumed':False}))
"""
(folder/'preflight.py').write_text(preflight)
proof={'at':datetime.datetime.now().astimezone().isoformat(),'remote_root':str(root),'namespace':str(ns),'logical_folder':str(logical),'output':str(out),'entry_SHA256':sha(entry),'reader_SHA256':sha(reader),'all_scientific_functions_full_AST_equal_with_scope_literal_alias_only':True,'original_sources_and_existing_original_archive_reused':True,'old_Mac_BLAS_pins_replaced_by_explicit_actual_Linux_metadata':True,'resource_preflight_Linux_only_not_numeric_relaxation':True,'numeric_attempt_consumed':False,'authority_request':'teacher3407_idle_wait_full0087_control','full46_qualified':False}
(root/'preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps({k:v.read_text() for k,v in files.items()}),text=True,capture_output=True,timeout=60)
with (D/'idle0087-Linux-full-pair-preparation-resumed-execution-20261102.json').open('x') as f:json.dump({'SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
if r.returncode:raise SystemExit(r.stderr)
with (D/'idle0087-Linux-full-pair-preparation-20261102.json').open('x') as f:f.write(r.stdout)
print(r.stdout)
