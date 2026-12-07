"""Transport original collector sources; run original two-family preflight on112.

Does not query or mutate ClearML, download model/data archives, collect the
unfinished task, or execute numerical oracles. All new SHA checks run on112.
"""
from pathlib import Path
import base64,json,shlex,subprocess
P=Path(__file__).absolute().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
R=P.parent.parent
E=P.parent/'teacher3407-3090-optimized-restart-20261029'
REMOTE=r'''
from pathlib import Path,PurePosixPath
import sys,json,base64,hashlib,tempfile,subprocess,shutil,os,datetime
p=json.load(sys.stdin);image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0]['Id']==image
assert not subprocess.check_output(['docker','ps','--format','{{.ID}}'],text=True).splitlines(),'preserve active112 tasks'
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage('/tmp').free>8*1024**3+64*1024**2
root=Path(tempfile.mkdtemp(prefix='rbf-teacher3407-original-collector-preflight-'));base=Path('/Volumes/Data/test/recover-before-fuse');pins={};total=0
for name,spec in p['files'].items():
 rel=PurePosixPath(name);assert rel.parts and not rel.is_absolute() and '..' not in rel.parts and '\\' not in name
 raw=base64.b64decode(spec['base64'],validate=True);total+=len(raw);assert total<64*1024**2
 assert len(raw)==spec['bytes'];dest=root/str(rel);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
 h=hashlib.sha256(raw).hexdigest();assert hashlib.sha256(dest.read_bytes()).hexdigest()==h
 pins[name]=dict(bytes=len(raw),sha256=h)
expected={p['join_relative']:'d839a0f92abda91c036008c2fb32247f5feea1474b5eb1f10cc7f7656a092220',p['family_relative']:'2136b194def7c3d370b87fcea933bd349888ff7e443d8002ed2202674cd08e26'}
for name,h in expected.items():assert pins[name]['sha256']==h
(root/'transport-source-SHA.json').write_text(json.dumps(pins,indent=2))
name='rbf-teacher3407-original-collector-preflight-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
cmd=['docker','run','--name',name,'--network=none','--read-only','--user='+str(os.getuid())+':'+str(os.getgid()),'--entrypoint=python','--mount','type=bind,src='+str(root)+',dst='+str(base),image,'-B',str(base/p['join_relative']),'--preflight-only','--output',str(base/'preflight-output')]
(root/'launch.json').write_text(json.dumps(dict(command=cmd,at=datetime.datetime.now().astimezone().isoformat(),new_resource_caps=False),indent=2))
r=subprocess.run(cmd,capture_output=True,text=True);(root/'stdout.log').write_text(r.stdout);(root/'stderr.log').write_text(r.stderr)
state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
result=dict(actual_container_exit_code=r.returncode,container=dict(Id=state['Id'],Image=state['Image'],State=state['State']),remote_stage=str(root),stdout=r.stdout,stderr=r.stderr,source_files=pins,source_bytes=total,model_or_numeric_oracles_called=False,task_terminal_collection_executed=False,source_files_and_failed_results_preserved=True,new_resource_caps=False,GPU_disabled=False,Mac_SHA_or_controls_executed=False)
if r.returncode==0:
 files={}
 for f in sorted((root/'preflight-output').rglob('*')):
  if not f.is_file():continue
  raw=f.read_bytes();files[str(f.relative_to(root))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
 proof=json.loads((root/'preflight-output/source-preflight.json').read_bytes())
 assert proof['all_source_checks_passed'] and proof['reports_validated']==0 and proof['numeric_executed'] is False and proof['full46_accepted'] is False
 result['files']=files
print(json.dumps(result))
'''
if __name__=='__main__':
    marker=P/'first-preflight-request.json'
    assert not marker.exists()
    sources=[E/'join_optimized_source_bound_reports.py',E/'check_source_family_reports.py',E/'collect_optimized_remaining45.py']
    restored=R/'teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/restored112-numeric-storage-preparation/entry'
    sources += [q for folder in [E/'entry',restored] for q in folder.iterdir() if q.is_file() and q.suffix in ['.py','.json']]
    files={str(q.relative_to(B)):dict(bytes=q.stat().st_size,base64=base64.b64encode(q.read_bytes()).decode()) for q in sources}
    payload=dict(files=files,join_relative=str((E/'join_optimized_source_bound_reports.py').relative_to(B)),family_relative=str((E/'check_source_family_reports.py').relative_to(B)))
    marker.write_text(json.dumps(dict(scope='first_original_two_family_report_only_collector_preflight_on112',automatic_retry=False,original_sources_unmodified=True)))
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=180)
    with (P/'remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout)
    with (P/'preflight-result.json').open('x') as f:json.dump({k:v for k,v in result.items() if k!='files'},f,indent=2)
    for name,s in result.get('files',{}).items():
        path=P/'readback'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(base64.b64decode(s['base64'],validate=True))
    assert result['actual_container_exit_code']==0,result['stderr']
    print(json.dumps(dict(original_two_family_preflight_passed=True,remote_stage=result['remote_stage'],source_bytes=result['source_bytes'],reports_validated=0,numeric_executed=False,full46_accepted=False)))
