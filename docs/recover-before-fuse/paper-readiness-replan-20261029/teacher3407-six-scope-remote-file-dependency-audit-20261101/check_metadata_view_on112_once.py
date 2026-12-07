"""Check candidate metadata transport on112; Mac only transports small metadata."""
from pathlib import Path
import base64,json,shlex,subprocess
P=Path(__file__).absolute().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
INDEX=P.parent/'full46-source-aware-five-scope-completion-20261030/summary-schema-v2/full46-source-aware-five-scope-report-index.json'
ORIGINAL=P.parent/'priority-source-aware-transition/join_original_six_scope_reports.py'
TEST=r'''
from pathlib import Path
from types import SimpleNamespace
import json,hashlib,ast,io,copy,stat,importlib.util
base=Path('/Volumes/Data/test/recover-before-fuse');p=json.loads((base/'payload.json').read_bytes())
def decode(key,checksum=None):
 raw=__import__('base64').b64decode(p[key],validate=True)
 if checksum:assert hashlib.sha256(raw).hexdigest()==checksum
 return raw
source=decode('candidate');original=decode('original','7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75')
(base/'original-report-helper.py').write_bytes(original)
ns={'__name__':'candidate_only'};exec(compile(source,'original_file_metadata_transport.py','exec'),ns)
index=json.loads(decode('index','eb255089f06c0ca752b37ed20eb3f6f888b9ec8dab43a102e2915d4ef2f0612b'));expected={}
observation=json.loads(decode('observation','716da48f521c37d64faf6472ed451be4bdddb64c3a4b5ec32c140ffb7f45810a'))
observed={r['sequence']:r for r in observation['files']}
for row in index['reports']:
 raw=__import__('base64').b64decode(p['receipts'][row['sequence_id']],validate=True);assert len(raw)==row['receipt']['bytes'] and hashlib.sha256(raw).hexdigest()==row['receipt']['sha256']
 receipt=json.loads(raw);expected[row['sequence_id']]=receipt.get('original_database',receipt.get('database'))
 assert observed[row['sequence_id']]['receipt_reference']==row['receipt']
view,counts=ns['make_metadata_view'](observation,expected);assert len(expected)==46 and counts['original_database_payload_reads']==0
# Real files were observed on Mac; this is metadata binding, not a fresh DB SHA
# or an execution of the original full46 source reader.
controls=[]
def reject(name,fn):
 try:fn()
 except (AssertionError,ValueError,PermissionError,KeyError,TypeError):controls.append(name)
 else:raise AssertionError('bad metadata accepted: '+name)
fixture=base/'fixture-source.bin';fixture.write_bytes(b'original bytes for a synthetic file')
s=fixture.stat();ref=dict(path=str(fixture),bytes=s.st_size,sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
o=dict(kind='original_five_scope_database_current_file_metadata_only',files=[dict(sequence='fixture',original_database_reference=ref,source_payload_read=False,symlink_components=[],observed_stat=dict(mode=s.st_mode,inode=s.st_ino,device=s.st_dev,nlink=s.st_nlink,uid=s.st_uid,gid=s.st_gid,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns))])
v,c=ns['make_metadata_view'](o,{'fixture':ref});assert v(fixture).is_file()==fixture.is_file() and v(fixture).stat().st_size==fixture.stat().st_size;controls.append('real fixture existence and size exact')
method=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='five_reports')
loop=next(n for n in method.body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='files')
program=compile(ast.Module(body=[loop],type_ignores=[]),'<exact-original-file-check-loop>','exec')
env=dict(files=[ref],completed={'database':ref},Path=v);exec(program,env);controls.append('unchanged original DB existence-size branch')
reject('body read forbidden',lambda:v(fixture).read_bytes())
for key,value in [('size',s.st_size+1),('mode',stat.S_IFDIR),('mode',stat.S_IFLNK)]:
 bad=copy.deepcopy(o);bad['files'][0]['observed_stat'][key]=value;reject('invalid actual '+key+str(value),lambda:ns['make_metadata_view'](bad,{'fixture':ref}))
bad=copy.deepcopy(o);bad['files'][0]['observation_error']={'type':'FileNotFoundError'};reject('missing source',lambda:ns['make_metadata_view'](bad,{'fixture':ref}))
bad=copy.deepcopy(o);bad['files'][0]['symlink_components']=[str(fixture)];reject('symlink source',lambda:ns['make_metadata_view'](bad,{'fixture':ref}))
bad=copy.deepcopy(o);bad['files'][0]['source_payload_read']=True;reject('false metadata-only claim',lambda:ns['make_metadata_view'](bad,{'fixture':ref}))
bad=copy.deepcopy(o);bad['files'][0]['original_database_reference']['sha256']='0'*64;reject('wrong prior source SHA binding',lambda:ns['make_metadata_view'](bad,{'fixture':ref}))
ns['compare_before_after'](o,copy.deepcopy(o));controls.append('unchanged before-after exact')
for field in ['size','inode','device','mtime_ns','ctime_ns']:
 after=copy.deepcopy(o);after['files'][0]['observed_stat'][field]+=1;reject('source changed '+field,lambda:ns['compare_before_after'](o,after))
fake=SimpleNamespace(Path=Path,__file__=str(base/'original-report-helper.py'))
with ns['installed'](fake,o,{'fixture':ref}) as seen:
 exec(program,dict(files=[ref],completed={'database':ref},Path=fake.Path));assert seen['original_database_stat_calls']>=2
assert fake.Path is Path;controls.append('original helper Path restored')
try:
 with ns['installed'](fake,o,{'fixture':ref}):raise RuntimeError('controlled exception')
except RuntimeError:pass
assert fake.Path is Path;controls.append('original helper Path restored on exception')
assert fixture.read_bytes()==b'original bytes for a synthetic file'
result=dict(candidate_SHA256=hashlib.sha256(source).hexdigest(),candidate_bytes=len(source),original_helper_source_SHA256=hashlib.sha256(original).hexdigest(),original_file_check_loop_AST_SHA256=hashlib.sha256(ast.dump(loop,include_attributes=False).encode()).hexdigest(),controls_passed=len(controls),controls=controls,actual_qualified46_receipt_SHA_bindings_rechecked=True,actual46_original_file_metadata_matches_receipts=True,actual_original_DB_bodies_read=False,actual_full46_source_or_cross_scope_join_executed=False,new_original_database_placeholders_created=False,source_predicates_skipped=False,transport_changes_report_helper_Path_dependency_only=True,fresh_before_after_metadata_required_for_any_future_join=True,full_teacher_scientific_acceptance=False,protocol_limits=ns['protocol_limits']())
print(json.dumps(result))
'''
REMOTE=r'''
from pathlib import Path
import json,sys,tempfile,subprocess,datetime,hashlib,base64
p=json.load(sys.stdin);root=Path(tempfile.mkdtemp(prefix='rbf-source-file-metadata-view-control-'));(root/'payload.json').write_text(json.dumps(p['payload']));(root/'test.py').write_text(p['test'])
name='rbf-source-file-metadata-view-control-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S');image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
cmd=['docker','run','--name',name,'--read-only','--network=none','--mount','type=bind,src='+str(root)+',dst=/Volumes/Data/test/recover-before-fuse','--entrypoint=python',image,'-B','/Volumes/Data/test/recover-before-fuse/test.py']
r=subprocess.run(cmd,capture_output=True,text=True);(root/'stdout.log').write_text(r.stdout);(root/'stderr.log').write_text(r.stderr)
print(json.dumps(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_synthetic_control_root=str(root),real_source_databases_not_materialized=True)))
'''
if __name__=='__main__':
    marker=P/'metadata-view-control-once-request.json';assert not marker.exists()
    index=json.loads(INDEX.read_text())
    payload=dict(candidate=base64.b64encode((P/'original_file_metadata_transport.py').read_bytes()).decode(),original=base64.b64encode(ORIGINAL.read_bytes()).decode(),index=base64.b64encode(INDEX.read_bytes()).decode(),observation=base64.b64encode((P/'original-database-current-Mac-file-metadata.json').read_bytes()).decode(),receipts={r['sequence_id']:base64.b64encode(Path(r['receipt']['path']).read_bytes()).decode() for r in index['reports']})
    marker.write_text(json.dumps(dict(synthetic_controls_and_original_small_receipt_SHA_only=True,actual_final_join=False,automatic_retry=False)))
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(payload=payload,test=TEST)),text=True,capture_output=True,timeout=120)
    with (P/'metadata-view-control-remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout);assert result['exit']==0,result['stderr']
    with (P/'metadata-view-controls-and46-receipt-binding.json').open('x') as f:f.write(result['stdout'])
    print(result['stdout'])
