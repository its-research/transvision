"""Prepare an unexecuted original-gate path repair, with all checks on112."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
REMOTE=r"""
import sys,json,base64,hashlib,ast,datetime,tempfile,copy,shutil,os
from pathlib import Path,PurePosixPath
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-original-namespace-materialization-repair-20261102');root.mkdir(exist_ok=False)
sources={k:base64.b64decode(v).decode() for k,v in p['sources'].items()};sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert sha(sources['bootstrap'])=='aa2eaa110a0e13197dfe6c63e1ff80433552a7d6ba14a86b4957c00035a7009f'
assert sha(sources['dispatch'])=='362dd4d1c42e796011a77ac2cd25720a92ad89faea70fa843b548a4fbd8aec2c'
assert sha(sources['collector'])=='0810790c54307a9871001cecf6afe868ae5190f4be6305cca3d4468dd6f5bcea'
job=root/'job';job.mkdir()
for row in p['gate_files']:
 q=job/row['name'];q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(base64.b64decode(row['data']))
manifest=json.loads((job/'gates/manifest.json').read_bytes());manifest_sha=hashlib.sha256((job/'gates/manifest.json').read_bytes()).hexdigest()
assert len(manifest['files'])==5 and manifest['total_bytes']==18905
pins=json.loads(base64.b64decode(p['job_pins']));assert pins['gates/manifest.json']==manifest_sha
for row in p['gate_files']:assert hashlib.sha256((job/row['name']).read_bytes()).hexdigest()==pins[row['name']]
helper='''def materialize_original_namespace(job,base):
 job=Path(job);base=Path(base);manifest_path=job/'gates/manifest.json'
 expected=json.loads((job/'source-pins.json').read_bytes())['gates/manifest.json']
 assert sha(manifest_path)==expected
 manifest=json.loads(manifest_path.read_bytes());assert len(manifest['files'])==5 and manifest['total_bytes']==18905
 source_pins=json.loads((job/'source-pins.json').read_bytes());frozen_names=sorted(n for n in source_pins if n.startswith('frozen/'))
 assert len(frozen_names)==25
 frozen_rows=[]
 for name in frozen_names:
  relative=PurePosixPath(name).relative_to('frozen');assert not relative.is_absolute() and '..' not in relative.parts
  source=job/name;target=base/'source-freezes'/relative
  assert not any(q.is_symlink() for q in (source,*source.parents,target,*target.parents))
  raw=source.read_bytes();assert hashlib.sha256(raw).hexdigest()==source_pins[name]
  if target.exists():assert target.is_file() and target.read_bytes()==raw
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   target.chmod(0o444)
  assert target.stat().st_size==len(raw) and sha(target)==source_pins[name]
  frozen_rows.append(dict(source=name,destination='source-freezes/'+str(relative),bytes=len(raw),sha256=source_pins[name]))
 assert sum(r['bytes'] for r in frozen_rows)==255791
 roles=set();seen=set();rows=[]
 for row in manifest['files']:
  rel=PurePosixPath(row['bundle_relative_path'])
  assert not rel.is_absolute() and '..' not in rel.parts and str(rel) not in seen
  assert str(BASE/rel)==row['path']
  source=job/'gates'/rel;target=base/rel
  assert not any(q.is_symlink() for q in (source,*source.parents,target,*target.parents))
  raw=source.read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  if target.exists():assert target.is_file() and target.read_bytes()==raw
  else:
   target.parent.mkdir(parents=True,exist_ok=True)
   with target.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
   target.chmod(0o444)
  assert target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
  seen.add(str(rel));roles.add(row['role']);rows.append(dict(row))
 assert roles=={'gate','action_gate','own_gate','feature_gate','capacity_gate'} and len(seen)==5
 from verify_semantic_gate_runtime_binding_candidate import verify
 original=verify(base,manifest_path,expected)
 assert original['verified_files']==5 and original['verified_bytes']==18905 and original['gate_receipt_bytes_bound'] is True
 return dict(original_manifest_SHA256=expected,files=rows,frozen_original_files=frozen_rows,materialized_original_files=30,materialized_original_bytes=274696,original_frozen_binding=original,all_five_original_receipt_bytes_materialized=True,numeric_or_model_acceptance=False)
'''
boot=sources['bootstrap'];anchor='def main():\n';assert boot.count(anchor)==1
boot=boot.replace(anchor,helper+'\n'+anchor)
line="  assert shutil.disk_usage(workspace).free>=POST_INPUT_FREE\n"
added="  report['gate_receipts']=materialize_original_namespace(job,BASE);durable(workspace/'original-gates-materialization.json',report['gate_receipts']);print(json.dumps(dict(stage='original_namespace_materialized',files=30,bytes=274696)),flush=True)\n"
assert boot.count(line)==1;boot=boot.replace(line,added+line)
upload="uploads=[('storage-routing',workspace/'storage-routing.json')"
assert boot.count(upload)==1;boot=boot.replace(upload,"uploads=[('original-gates-materialization',workspace/'original-gates-materialization.json'),('storage-routing',workspace/'storage-routing.json')")
restored=boot.replace(helper+'\n','',1).replace(added,'',1).replace("uploads=[('original-gates-materialization',workspace/'original-gates-materialization.json'),('storage-routing',workspace/'storage-routing.json')",upload,1)
assert ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(sources['bootstrap']),include_attributes=False)
# Test actual packaged original receipts with the unchanged original binding function.
env={'Path':Path,'PurePosixPath':PurePosixPath,'json':json,'hashlib':hashlib,'os':os,'BASE':Path('/Volumes/Data/test/recover-before-fuse'),'sha':lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()}
exec(compile(helper,'<materialization candidate>','exec'),env)
(job/'source-pins.json').write_text(json.dumps(pins));sys.path.insert(0,str(job))
checks=[]
def fresh():return Path(tempfile.mkdtemp(prefix='gate-control-',dir=root))
base=fresh();verify=__import__('verify_semantic_gate_runtime_binding_candidate').verify
try:verify(base,job/'gates/manifest.json',manifest_sha)
except ValueError as e:assert str(e)=='missing or symlink gate receipt';checks.append('original missing-path failure reproduced with packaged files')
else:raise AssertionError('missing gates accepted')
result=env['materialize_original_namespace'](job,base);assert result['all_five_original_receipt_bytes_materialized'];checks.append('actual five packaged original receipts materialized and frozen binding passed')
env['materialize_original_namespace'](job,base);checks.append('identical existing receipts retained')
first=manifest['files'][0];target=base/first['bundle_relative_path'];target.chmod(0o644);target.write_bytes(b'bad')
try:env['materialize_original_namespace'](job,base)
except AssertionError:assert target.read_bytes()==b'bad';checks.append('different existing receipt rejected without overwrite')
else:raise AssertionError('existing corruption accepted')
for index,row in enumerate(manifest['files']):
 target=job/'gates'/row['bundle_relative_path'];raw=target.read_bytes();target.write_bytes(raw+b'x')
 try:env['materialize_original_namespace'](job,fresh())
 except AssertionError:checks.append('packaged receipt tamper rejected '+row['role'])
 else:raise AssertionError('source tamper accepted')
 target.write_bytes(raw)
for label,change in [('absolute',lambda m:m['files'][0].update(bundle_relative_path='/escape')),('parent',lambda m:m['files'][0].update(bundle_relative_path='../escape')),('wrong_original_path',lambda m:m['files'][0].update(path='/other')),('missing_role',lambda m:m['files'][0].update(role='other')),('duplicate_path',lambda m:m['files'][1].update(bundle_relative_path=m['files'][0]['bundle_relative_path']))]:
 m=copy.deepcopy(manifest);change(m);raw=(job/'gates/manifest.json').read_bytes();(job/'gates/manifest.json').write_text(json.dumps(m));newpins=dict(pins);newpins['gates/manifest.json']=env['sha'](job/'gates/manifest.json');(job/'source-pins.json').write_text(json.dumps(newpins))
 try:env['materialize_original_namespace'](job,fresh())
 except (AssertionError,FileNotFoundError,ValueError):checks.append('reject '+label)
 else:raise AssertionError('unsafe manifest accepted '+label)
 (job/'gates/manifest.json').write_bytes(raw);(job/'source-pins.json').write_text(json.dumps(pins))
base=fresh();target=base/manifest['files'][0]['bundle_relative_path'];target.parent.mkdir(parents=True);target.symlink_to(job/'gates'/manifest['files'][0]['bundle_relative_path'])
try:env['materialize_original_namespace'](job,base)
except AssertionError:checks.append('symlink destination rejected')
else:raise AssertionError('symlink accepted')
bootname='split-bootstrap-original-namespace-repair-20261102.py';oldname='split-bootstrap-disjoint-four-20261102.py';oldsha=sha(sources['bootstrap']);newsha=sha(boot)
dispatch=sources['dispatch'].replace(oldname,bootname).replace(oldsha,newsha).replace("REC=C/'authorized-full46-submission.json'","REC=C/'authorized-full46-original-namespace-retry-20261102.json'")
oldparse="parser.add_argument('--explicit-split-storage-once-approved',action='store_true');args=parser.parse_args()"
newparse="parser.add_argument('--explicit-split-storage-once-approved',action='store_true');parser.add_argument('--authorization',type=Path,required=True);args=parser.parse_args()"
assert dispatch.count(oldparse)==1;dispatch=dispatch.replace(oldparse,newparse)
auth='''grant=json.loads(args.authorization.read_bytes())
assert grant['approved'] is True and grant['scope']=='mainforest2027_original_namespace_materialization_full46_retry_once'
assert type(grant['maximum_attempts']) is int and grant['maximum_attempts']==1 and grant['automatic_retry'] is False
assert grant['previous_failed_task']=='fb8dc175d0cb45f3bc8903a9cd6efebc' and grant['bootstrap_SHA256']==BOOTPIN
assert grant['source_packages_unchanged'] is True and grant['events']==7445 and grant['sequences']==46 and grant['factor_rows']==225177
assert grant['reuse6_fresh40'] is True and grant['preserve_live_tasks'] is True
previous=Task.get_task(task_id=grant['previous_failed_task']);previous.reload();assert str(previous.status)=='failed'
assert previous.data.script.diff==(C/'split-bootstrap-disjoint-four-20261102.py').read_text()
assert sha(Path('/Volumes/Data/test/recover-before-fuse/mainforest2027-fb8dc175-failed-terminal-readback-20261102/collection-state.json'))=='2a13c4f169ab151b1e1abd54f6df771d39278303ff8f5e93ec703d31f2476989'
'''.replace('BOOTPIN',repr(newsha))
mark="with (C/'authorized-full46-dispatch.lock').open('a') as lock:";assert dispatch.count(mark)==1;dispatch=dispatch.replace(mark,auth+'\n'+mark)
collector=sources['collector'].replace(oldname,bootname).replace(oldsha,newsha).replace("subpath=C/'authorized-full46-submission.json'","subpath=C/'authorized-full46-original-namespace-retry-20261102.json'")
files={bootname:boot,'dispatch_original_namespace_repair_once_20261102.py':dispatch,'collect_original_namespace_repair_outputs_20261102.py':collector}
for n,s in files.items():compile(s,n,'exec');(root/n).write_text(s)
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),failure_task='fb8dc175d0cb45f3bc8903a9cd6efebc',failure_before_numeric=True,job_gate_files=5,job_gate_bytes=18905,additional_frozen_files=25,additional_frozen_bytes=255791,complete_namespace_materialized_files=30,complete_namespace_materialized_bytes=274696,all_packaged_gate_bytes_match_original_manifest=True,controls=checks,control_count=len(checks),unchanged_original_binding_function_SHA256=pins['verify_semantic_gate_runtime_binding_candidate.py'],bootstrap_original_AST_restored_after_removing_materialization_only=True,original_published_packages_unchanged=True,original_CPU_RAM_GPU_storage_numeric_and_tolerance_gates_retained=True,files=[dict(name=n,bytes=len(s.encode()),sha256=sha(s)) for n,s in files.items()],retry_authorized=False,retry_attempt_used=0,new_package_publication_required=False,all_old_failure_evidence_preserved=True,Mac_computation=False)
(root/'preparation.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(proof=proof,files={n:base64.b64encode(s.encode()).decode() for n,s in files.items()})))
"""
sources={'bootstrap':C/'split-bootstrap-disjoint-four-20261102.py','dispatch':C/'dispatch_split_disjoint_remote_SHA_once_20261102.py','collector':C/'collect_split_disjoint_four_outputs_20261102.py'}
manifest=json.loads((C/'job/gates/manifest.json').read_text());gatepaths=['gates/manifest.json','verify_semantic_gate_runtime_binding_candidate.py']+['gates/'+r['bundle_relative_path'] for r in manifest['files']]+[n for n in json.loads((C/'job/source-pins.json').read_text()) if n.startswith('frozen/')]
p=dict(sources={k:base64.b64encode(f.read_bytes()).decode() for k,f in sources.items()},gate_files=[dict(name=n,data=base64.b64encode((C/'job'/n).read_bytes()).decode()) for n in gatepaths],job_pins=base64.b64encode((C/'job/source-pins.json').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
(H/'preparation-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for n,b in v['files'].items():
 with (C/n).open('xb') as f:f.write(base64.b64decode(b,validate=True))
(H/'preparation-on112.json').write_text(json.dumps(v['proof'],indent=2)+'\n');print(json.dumps(v['proof']))
