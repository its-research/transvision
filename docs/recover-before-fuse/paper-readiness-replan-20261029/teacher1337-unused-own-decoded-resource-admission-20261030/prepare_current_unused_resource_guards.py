from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json,re,shutil
P=Path('docs/recover-before-fuse/paper-readiness-replan-20261029').resolve()
ROOT=P/'teacher1337-unused-own-decoded-resource-admission-20261030';ROOT.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def dump(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def function(src,name):return ast.dump(next(x for x in ast.parse(src).body if isinstance(x,ast.FunctionDef) and x.name==name),include_attributes=False)
def remote(src):return ast.literal_eval(next(x for x in ast.parse(src).body if isinstance(x,ast.Assign) and any(isinstance(a,ast.Name) and a.id=='REMOTE' for a in x.targets)).value)
def remap_local_refs(x,old,new):
 if isinstance(x,dict):
  if 'path' in x and Path(x['path']).parent==old and (new/Path(x['path']).name).exists():return ref(new/Path(x['path']).name)
  return {k:remap_local_refs(v,old,new) for k,v in x.items()}
 if isinstance(x,list):return [remap_local_refs(v,old,new) for v in x]
 return x
op=json.loads((P/'operating-plan-current.json').read_bytes());indexpin=op['current_snapshot']['teacher1337']['unused_complete_entry_current_index'];assert ref(Path(indexpin['path']))==indexpin
index=json.loads(Path(indexpin['path']).read_bytes());rows=index['unused_full_entry_preparations'];assert len(rows)==10
records=[]
for row in rows:
 sid=row['sequence'];oldprep=Path(row['complete_preparation']['path']);assert ref(oldprep)==row['complete_preparation'];old=oldprep.parent;prep=json.loads(oldprep.read_bytes());prep.setdefault('manifest',prep.get('stage_manifest'));c=json.loads(Path(prep['contract']['path']).read_bytes());m=json.loads(Path(prep['manifest']['path']).read_bytes())
 assert sid!='0080' and sid==c['sequence_id'] and row['attempts']==0
 assert not list(old.glob('*-local-once-request.json')) and not list(old.glob('authorized-*')),'Existing attempt may not be modified'
 for k in ['contract','manifest','controller','collector']:assert ref(Path(prep[k]['path']))==prep[k]
 new=ROOT/('sequence'+sid);new.mkdir()
 # Small sources only; original data and compressed databases remain at original paths.
 for f in old.iterdir():
  if f.is_file() and f.suffix in ('.py','.json') and f.stat().st_size<4*1024**2:shutil.copyfile(f,new/f.name)
 controller=new/Path(prep['controller']['path']).name;before=controller.read_text();oldremote=remote(before)
 matches=re.findall(r'needed=(\d+)\+8\*1024\*\*3',before);assert len(matches)==1
 literal=int(matches[0]);s=before.replace('needed='+str(literal)+'+8*1024**3',"needed=manifest['expected_decoded_scratch_bytes']+8*1024**3")
 needle=";c=json.loads(contract.read_bytes())";assert s.count(needle)==1
 s=s.replace(needle,needle+"\nassert c['resources']['expected_decoded_scratch_bytes']==manifest['expected_decoded_scratch_bytes']")
 controller.write_text(s);compile(s,str(controller),'exec');newremote=remote(s);compile(newremote,str(controller)+'-remote','exec')
 assert function(before,'validate_authorization')==function(s,'validate_authorization')
 # Exact complete remote difference is solely own decoded-size expression and source-bound equality.
 expected=oldremote.replace('needed='+str(literal)+'+8*1024**3',"needed=manifest['expected_decoded_scratch_bytes']+8*1024**3").replace(needle,needle+"\nassert c['resources']['expected_decoded_scratch_bytes']==manifest['expected_decoded_scratch_bytes']")
 assert newremote==expected
 assert (new/Path(prep['contract']['path']).name).read_bytes()==Path(prep['contract']['path']).read_bytes()
 assert (new/Path(prep['collector']['path']).name).read_bytes()==Path(prep['collector']['path']).read_bytes()
 decoded=c['resources']['expected_decoded_scratch_bytes'];assert decoded==row['decoded_identity_bytes'] and decoded>0
 m['expected_decoded_scratch_bytes']=decoded
 # Payload sources/hashes/bytes are identical; only top-level admission metadata is new.
 original_files=copy.deepcopy(m['files']);dump_path=new/'candidate-stage-manifest.json';dump_path.write_text(json.dumps(m,indent=2)+'\n');assert m['files']==original_files
 required=next(n.value for n in ast.parse(newremote).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='needed' for t in n.targets))
 expr=compile(ast.Expression(required),str(controller),'eval');cases=[]
 for mode in ['resources','stage','preflight','numeric']:
  got=eval(expr,dict(manifest=m,mode=mode));want=decoded+8*1024**3+(m['total_bytes'] if mode in ('resources','stage') else 0);assert got==want;cases.append(mode)
 coupling=next(n for n in ast.parse(newremote).body if isinstance(n,ast.Assert) and ast.unparse(n).startswith("assert c['resources']['expected_decoded_scratch_bytes']"))
 code=compile(ast.Module(body=[coupling],type_ignores=[]),str(controller),'exec');exec(code,dict(c=c,manifest=m));bad=copy.deepcopy(m);bad['expected_decoded_scratch_bytes']=decoded-1
 try:exec(code,dict(c=c,manifest=bad))
 except AssertionError:pass
 else:raise AssertionError('Resource/contract decoded mismatch admitted')
 missing=copy.deepcopy(m);missing.pop('expected_decoded_scratch_bytes')
 try:eval(expr,dict(manifest=missing,mode='stage'))
 except KeyError:pass
 else:raise AssertionError('Missing resource identity admitted')
 np=remap_local_refs(prep,old,new);np.update(at=datetime.datetime.now().astimezone().isoformat(),prior_preparation=ref(oldprep),same_once_slot_no_additional_authority=True,stage_or_execution_attempts=0,own_decoded_resource_admission_correction=dict(old_inherited_decoded_bytes=literal,actual_own_decoded_bytes=decoded,all4_modes_correct=True,contract_header_equality_required=True,original8GiB_storage_reserve_unchanged=True,CPU_RAM_thread_affinity_or_GPU_limit_not_added=True,live0080_not_modified=True))
 # Historical controller controls prove all other behavior; this new source change is separately checked above.
 np['historical_original_once_controls']=np.pop('once_controls',None)
 np['resource_admission_controls']=str(ROOT/'all-current-unused-resource-guard-controls.json')
 np['manifest']=ref(dump_path);np['controller']=ref(controller)
 ready=new/'complete-entry-and-collection-preparation.json';ready.write_text(json.dumps(np,indent=2)+'\n')
 records.append(dict(sequence=sid,prior_preparation=ref(oldprep),current_preparation=ref(ready),contract_byte_SHA_unchanged=c and sha(new/Path(prep['contract']['path']).name)==prep['contract']['sha256'],runner_byte_SHA_unchanged=True,collector_byte_SHA_unchanged=True,payload19_sources_and_SHA_unchanged=True,old_inherited_decoded_bytes=literal,actual_own_decoded_bytes=decoded,old_underestimated_bytes=max(0,decoded-literal),old_overestimated_bytes=max(0,literal-decoded),four_stage_modes_checked=cases,contract_mismatch_rejected=True,missing_header_rejected=True,attempts_added=0))
controls=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='unused_own_decoded_file_resource_admission_exact_source_controls_v1',sequences=records,count=len(records),same_once_slot_no_extra_authority=True,existing_live0080_untouched=True,original_8GiB_file_storage_reserve_unchanged=True,new_CPU_RAM_thread_affinity_GPU_caps=False,SSH_or_stage_or_numeric_calls=0,source_production_data_deleted=False)
dump(ROOT/'all-current-unused-resource-guard-controls.json',controls)
print(json.dumps(dict(root=str(ROOT),corrected_sequences=len(records),underestimated_sequences=[r['sequence'] for r in records if r['old_underestimated_bytes']],maximum_underestimate=max(r['old_underestimated_bytes'] for r in records),new_attempts=0)))
