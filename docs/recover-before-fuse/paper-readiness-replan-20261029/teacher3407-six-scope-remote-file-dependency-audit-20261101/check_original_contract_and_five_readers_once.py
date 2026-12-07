"""First original contract/report-reader check in the complete112 mirror.
No numeric oracle, model or database body is executed/read. Mac only observes
original OS file attributes; unchanged report functions execute on112.
"""
from pathlib import Path
import base64,copy,datetime,json,subprocess,shlex
D=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
def observe(template):
 result=copy.deepcopy(template);result['at']=datetime.datetime.now().astimezone().isoformat()
 for row in result['files']:
  p=Path(row['original_database_reference']['path']);row.pop('observation_error',None);row['source_payload_read']=False
  row['symlink_components']=[str(q) for q in (p,*p.parents) if q.is_symlink()]
  try:
   s=p.stat();row['observed_stat']=dict(mode=s.st_mode,inode=s.st_ino,device=s.st_dev,nlink=s.st_nlink,uid=s.st_uid,gid=s.st_gid,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
  except OSError as e:row['observation_error']=dict(type=type(e).__name__,message=str(e))
 return result
TEST=r'''
from pathlib import Path
import sys,json,hashlib,importlib.util,time
if sys.flags.optimize:raise RuntimeError('Original report assertions must remain enabled')
B=Path('/Volumes/Data/test/recover-before-fuse');P=B/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029';F=P/'priority-source-aware-transition'
assert hashlib.sha256((F/'join_original_six_scope_reports.py').read_bytes()).hexdigest()=='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'
sys.path.insert(0,str(F));import join_original_six_scope_reports as original
sys.path.insert(0,str(P/'full46-source-aware-five-scope-completion-20261030'));import source_aware_five_reports as aware
assert hashlib.sha256(Path(aware.__file__).read_bytes()).hexdigest()=='61f8fb00d0ddf779b7b38dfab60924c975c77990834a8ef33503768fc306b871'
helper=Path('/check/original_file_metadata_transport.py');assert hashlib.sha256(helper.read_bytes()).hexdigest()=='d6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf'
spec=importlib.util.spec_from_file_location('original_storage_metadata_view',helper);view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
start=time.monotonic();cpu=time.process_time();base,data,pins,reference,unused=original.load_contract()
index_path=P/'full46-source-aware-five-scope-completion-20261030/summary-schema-v2/full46-source-aware-five-scope-report-index.json';raw=index_path.read_bytes();assert hashlib.sha256(raw).hexdigest()=='eb255089f06c0ca752b37ed20eb3f6f888b9ec8dab43a102e2915d4ef2f0612b';index=json.loads(raw)
before=json.loads(Path('/check/before.json').read_bytes());observed={r['sequence']:r for r in before['files']};expected={}
for row in index['reports']:
 receipt=original.original.read_ref(row['receipt']);expected[row['sequence_id']]=receipt.get('original_database',receipt.get('database'));assert observed[row['sequence_id']]['receipt_reference']==row['receipt']
records=[]
with view.installed(original,before,expected) as counts:
 for record in index['reports']:
  sid=record['sequence_id'];context=original.sequence_context(base,data,reference,sid);receipt,values,refs,protocol=aware.five_report_values(record,context,original)
  assert set(refs)==set(original.original.ORDER)
  records.append(dict(sequence=sid,events=context['sequence']['expected_events'],original_five_report_refs=refs,receipt=record['receipt'],protocol=protocol))
assert len(records)==46 and len({r['sequence'] for r in records})==46
assert sum(r['protocol']=='unchanged_original_single_attempt_reader' for r in records)==45
assert sum(r['protocol']=='previously_qualified0056_cross_attempt_reader' for r in records)==1
assert sum(r['events'] for r in records)==7445 and counts['original_database_payload_reads']==0 and counts['original_database_stat_calls']>=90
proof=dict(kind='teacher3407_original_contract_and46_five_report_readers_on112_v1',records=records,original_load_contract_passed=True,original_single_attempt_function_calls=45,original_previously_qualified0056_cross_attempt_calls=1,events=7445,all_original_report_postconditions_preserved=True,original_source_functions_modified=False,only_storage_metadata_Path_binding_delegated=True,actual_metadata_predicate_counts=counts,big_database_payloads_available=False,big_database_new_SHA_claimed=False,numeric_oracles_or_models_recomputed=False,original_six_scope_source_SHA256=hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(),source_aware_reader_SHA256=hashlib.sha256(Path(aware.__file__).read_bytes()).hexdigest(),wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,before_after_source_stability_not_yet_checked=True,target_cross_scope_join_executed=False,full_teacher_qualified=False,priority_training_admitted=False)
Path('/check/reader-proof.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(original_load_contract_passed=True,original_five_readers_passed=46,events=7445,numeric_oracles_reexecuted=False)))
'''
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,tempfile,datetime,shutil
p=json.load(sys.stdin);mirror=Path('/home/lbin/rbf-teacher3407-five-scope-evidence-mirror-20261101');receipt=(mirror/'receipt.json').read_bytes();assert hashlib.sha256(receipt).hexdigest()=='d2b04c44e7b2e13fdfcbaa5498478a1198369362474fbe77c0a0e2b5c3534bd0';assert not (mirror/'failure.json').exists();assert shutil.disk_usage('/tmp').free>1024**3
old=Path('/tmp/rbf-source-file-metadata-view-control-9no36s_m/payload.json');oldp=json.loads(old.read_bytes());helper=base64.b64decode(oldp['candidate'],validate=True);assert hashlib.sha256(helper).hexdigest()=='d6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf'
root=Path(tempfile.mkdtemp(prefix='rbf-original46-five-reader-first-'));(root/'tmp').mkdir();(root/'original_file_metadata_transport.py').write_bytes(helper);(root/'before.json').write_text(json.dumps(p['before'],indent=2));(root/'check.py').write_text(p['test'])
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';name='rbf-original46-five-reader-first-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
cmd=['docker','run','--name',name,'--read-only','--network','none','--mount','type=bind,src='+str(mirror/'mirror')+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(root)+',dst=/check','-e','TMPDIR=/check/tmp','--entrypoint','python',image,'-B','/check/check.py']
(root/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),args=cmd),indent=2));r=subprocess.run(cmd,capture_output=True,text=True);(root/'stdout.log').write_text(r.stdout);(root/'stderr.log').write_text(r.stderr);(root/'exit.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode)))
print(json.dumps(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_stage=str(root),container=name,original_payloads_not_changed=True,numeric_oracle_not_invoked=True)))
'''
marker=D/'original46-reader-first-once-start.json';assert not marker.exists()
before=observe(json.loads((D/'original-database-current-Mac-file-metadata.json').read_text()))
with (D/'original46-reader-before-current-Mac-metadata.json').open('x') as f:json.dump(before,f,indent=2)
with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),scope='Read-only original existing report/source qualification; no numeric recomputation',automatic_retry=False),f,indent=2)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(before=before,test=TEST)),capture_output=True,text=True,timeout=180)
with (D/'original46-reader-first-transport.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
after=observe(before)
with (D/'original46-reader-after-current-Mac-metadata.json').open('x') as f:json.dump(after,f,indent=2)
assert r.returncode==0,r.stderr;result=json.loads(r.stdout)
with (D/'original46-reader-first-result.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result));assert result['exit']==0,'Retain failure; do not automatically retry original reader qualification'
FINAL=r'''
from pathlib import Path
import json,sys,hashlib,base64,importlib.util,datetime
p=json.load(sys.stdin);root=Path(p['root']);helper=root/'original_file_metadata_transport.py';assert hashlib.sha256(helper.read_bytes()).hexdigest()=='d6e0f1ce14e9469577174b62fd85da94f3cdb157691bf6a9d261de514f2b28bf';spec=importlib.util.spec_from_file_location('same_view',helper);view=importlib.util.module_from_spec(spec);spec.loader.exec_module(view)
before=json.loads((root/'before.json').read_bytes());view.compare_before_after(before,p['after']);(root/'after.json').write_text(json.dumps(p['after'],indent=2));proof=json.loads((root/'reader-proof.json').read_bytes());proof.update(before_after_source_stability_not_yet_checked=False,fresh_before_after_all46_original_file_metadata_stable=True,verification_finished_at=datetime.datetime.now().astimezone().isoformat(),before_metadata_SHA256=hashlib.sha256((root/'before.json').read_bytes()).hexdigest(),after_metadata_SHA256=hashlib.sha256((root/'after.json').read_bytes()).hexdigest());raw=(json.dumps(proof,indent=2)+'\n').encode();(root/'complete-reader-storage-view-proof.json').write_bytes(raw);print(json.dumps(dict(proof=base64.b64encode(raw).decode(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),actual_predicate_counts=proof['actual_metadata_predicate_counts'],original_readers=46,events=7445,wall_seconds=proof['wall_seconds'],CPU_seconds=proof['CPU_seconds'],full_teacher_qualified=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(FINAL)],input=json.dumps(dict(root=result['remote_stage'],after=after)),capture_output=True,text=True,timeout=45)
with (D/'original46-reader-source-stability-finalization.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr;proof=json.loads(r.stdout)
with (D/'original46-reader-storage-view-complete-proof.json').open('xb') as f:f.write(base64.b64decode(proof.pop('proof'),validate=True))
with (D/'original46-reader-storage-view-proof-identity.json').open('x') as f:json.dump(proof,f,indent=2)
print(json.dumps(proof))
