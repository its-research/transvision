"""Stage original small release/submission/0087 proofs; all SHA/report checks112.

No scientific output header is rewritten. No task-terminal claim, model,
numerical oracle, final collector, or registered output download is executed.
"""
from pathlib import Path
import base64,json,shlex,subprocess
P=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
E=P.parent/'teacher3407-3090-optimized-restart-20261029'
PILOT=B/'teacher3407-full0087-reference-complete-observation-20261028T0935'
REMOTE=r'''
from pathlib import Path,PurePosixPath
import sys,json,hashlib,base64,subprocess,datetime,os
p=json.load(sys.stdin);root=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl');base=Path('/Volumes/Data/test/recover-before-fuse')
assert root.is_dir() and not root.is_symlink()
pins=json.loads((root/'transport-source-SHA.json').read_bytes())
for name,s in pins.items():
 q=root/name;assert not q.is_symlink() and q.stat().st_size==s['bytes'] and hashlib.sha256(q.read_bytes()).hexdigest()==s['sha256']
added={}
for name,s in p['files'].items():
 rel=PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts
 raw=base64.b64decode(s['base64'],validate=True);assert len(raw)==s['bytes'] and len(raw)<1024**2
 dest=root/name;assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
 h=hashlib.sha256(raw).hexdigest();assert hashlib.sha256(dest.read_bytes()).hexdigest()==h;added[name]=dict(bytes=len(raw),sha256=h)
release_path=root/p['release'];submission_path=root/p['submission']
release=json.loads(release_path.read_bytes());submission=json.loads(submission_path.read_bytes())
release_sha=hashlib.sha256(release_path.read_bytes()).hexdigest();submission_sha=hashlib.sha256(submission_path.read_bytes()).hexdigest()
assert release_sha==submission['release_sha256']=='8f97111814bfb4f1306e7506af8f8407fe61bbac8592182e339778de1d47c482'
assert submission['task_id']=='18abed2123c14d63ac411ec7ea6ba611' and submission['stage']=='submitted'
assert submission['automatic_retry'] is False and submission['parallel_sequences']==8
assert submission['source_sha256']==release['bootstrap']['sha256']=='711b05277b6b5f48e8a1358176a71678f89740a79ceecb34160cd1f7b9020262'
assert submission['overlay_sha256']==release['optimized_overlay']['sha256']=='b951174d097f987d870bff55a8cc6f5938a9ea5052477b7a2b6fd6c29e7d0014'
assert submission['manifest_sha256']==release['candidate_manifest']['sha256']=='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
for spec in [release['bootstrap'],release['candidate_manifest']]:
 f=root/Path(spec['path']).relative_to(base);assert f.stat().st_size==spec['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==spec['sha256']
entry=root/p['entry'];script=r"""
from pathlib import Path
import sys,json,importlib.util,hashlib
entry=Path(sys.argv[1]);sys.path.insert(0,str(entry))
spec=importlib.util.spec_from_file_location('unchanged_original46_source_join',entry/'join_optimized_source_bound_reports.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=Path('/Volumes/Data/test/recover-before-fuse');pilot=base/'teacher3407-full0087-reference-complete-observation-20261028T0935'
record=dict(sequence_id='0087',path=str(pilot/'readback/output/independent-targets.json'),sha256=m.PILOT_REPORT,protocol='restored112_payload_cache',collection_receipt_path=str(pilot/'complete-pilot0087-readback.json'),collection_receipt_sha256=m.PILOT_RECEIPT)
r=m.transport_report(record,{},[])
out=base/'bound0087-report-only-check';out.mkdir()
proofs=m.source_checks({'restored112_payload_cache':[record]},out)
assert proofs['restored112_payload_cache']['subset']['sequences']==['0087']
assert r['events']==20 and r['numeric']['labels']==17307 and r['original_factors']['rows']==442
result=dict(original0087_transport_and30_report_conditions_passed=True,events=20,labels=17307,factor_rows=442,original_report_SHA=m.PILOT_REPORT,original_transport_receipt_SHA=m.PILOT_RECEIPT,numeric_oracles_reexecuted=False,full46_accepted=False)
(out/'original0087-binding-result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
"""
name='rbf-teacher3407-original0087-collector-binding-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
cmd=['docker','run','--name',name,'--read-only','--network=none','--user='+str(os.getuid())+':'+str(os.getgid()),'--mount','type=bind,src='+str(root)+',dst='+str(base),'--entrypoint=python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',script,str(base/p['entry'])]
r=subprocess.run(cmd,capture_output=True,text=True);(root/'bound0087.stdout.log').write_text(r.stdout);(root/'bound0087.stderr.log').write_text(r.stderr)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_stage=str(root),added_sources=added,original_release_SHA=release_sha,original_submission_SHA=submission_sha,actual_terminal_collection_executed=False,task_mutated=False,model_or_oracle_reexecuted=False)
if r.returncode==0:
 result['files']={}
 for f in sorted((root/'bound0087-report-only-check').glob('*.json')):
  raw=f.read_bytes();result['files'][str(f.relative_to(root))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
print(json.dumps(result))
'''
if __name__=='__main__':
    marker=P/'bind-original-inputs-once-request.json';assert not marker.exists()
    sources=[E/'dispatch/release.json',E/'dispatch/replace-state.json',E/'bootstrap/teacher3090_optimized_bootstrap.py',PILOT/'complete-pilot0087-readback.json',PILOT/'all-output-SHA-readback.json',PILOT/'readback/output/independent-targets.json']
    wire=dict(files={str(f.relative_to(B)):dict(bytes=f.stat().st_size,base64=base64.b64encode(f.read_bytes()).decode()) for f in sources},release=str((E/'dispatch/release.json').relative_to(B)),submission=str((E/'dispatch/replace-state.json').relative_to(B)),entry=str(E.relative_to(B)))
    marker.write_text(json.dumps(dict(original_source_fields_and_paths_preserved=True,numeric_executed=False,automatic_retry=False)))
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(wire),capture_output=True,text=True,timeout=120)
    with (P/'bind-original-inputs-remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    with (P/'bound-original-inputs-result.json').open('x') as f:json.dump({k:v for k,v in result.items() if k!='files'},f,indent=2)
    for name,s in result.get('files',{}).items():
        dest=P/'readback'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(base64.b64decode(s['base64'],validate=True))
    assert result['exit']==0,result['stderr']
    print(json.dumps({k:result[k] for k in ['exit','stdout','remote_stage','original_release_SHA','original_submission_SHA','actual_terminal_collection_executed']}))
