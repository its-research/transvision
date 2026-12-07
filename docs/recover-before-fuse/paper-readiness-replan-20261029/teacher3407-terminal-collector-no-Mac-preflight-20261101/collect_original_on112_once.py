"""Use original collector in frozen112 image after actual completed only.

Mac performs API observation/transport/metadata storage. Original artifact SHA,
source validation and full45/46 joins stay on112. No submit/stop/retry APIs.
"""
from pathlib import Path
import argparse,json,shlex,subprocess,datetime
P=Path(__file__).absolute().parent
TASK='18abed2123c14d63ac411ec7ea6ba611'
ROOT='/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl'
REMOTE=r'''
from pathlib import Path
import sys,json,subprocess,hashlib,shutil,datetime,os
p=json.load(sys.stdin);root=Path('/tmp/rbf-teacher3407-original-collector-preflight-ml9a45sl');base=Path('/Volumes/Data/test/recover-before-fuse')
assert root.is_dir() and not any(q.is_symlink() for q in (root,*root.parents))
for name,s in p['pins'].items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
 q=root/rel;assert q.is_file() and not q.is_symlink() and q.stat().st_size==s['bytes']
 assert hashlib.sha256(q.read_bytes()).hexdigest()==s['sha256']
assert p['pins'][p['collector']]['sha256']=='8776382c61364d71d55ce2691f43ef7ae07bc3120c0882edc54d8f22a7fc124a'
assert p['pins'][p['release']]['sha256']=='8f97111814bfb4f1306e7506af8f8407fe61bbac8592182e339778de1d47c482'
assert p['pins'][p['submission']]['sha256']=='641c4d0b45bac7119638d5efb705c2c6267a74d3451f1bc469065f078c242f63'
assert p['task_id']=='18abed2123c14d63ac411ec7ea6ba611' and p['status']=='completed'
assert not subprocess.check_output(['docker','ps','--format','{{.ID}}'],text=True).splitlines(),'preserve active112 tasks'
mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
needed=sum(p['artifact_sizes'])+8*1024**3+2*1024**2
assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage(root).free>needed
anchor=root/'terminal-collection-output'
if not anchor.exists():anchor.mkdir()
assert anchor.is_dir() and not anchor.is_symlink() and not any(anchor.iterdir()),'Owned readonly-parent child mount anchor must be empty'
marker=root/'final-original-collector-once-request.json';assert not marker.exists()
record=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=p['task_id'],original_collector_sha256=p['pins'][p['collector']]['sha256'],release_SHA=p['pins'][p['release']]['sha256'],submission_SHA=p['pins'][p['submission']]['sha256'],automatic_retry=False,existing_tasks_modified=False,resource_required_free_bytes=needed)
with marker.open('x') as f:json.dump(record,f,indent=2)
work=root/'final-collector-work';output=root/'terminal-output-parent';work.mkdir();output.mkdir();(work/'tmp').mkdir();(work/'cache').mkdir()
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0]['Id']==image
bootstrap=r"""
import sys,json,os,runpy
p=json.load(sys.stdin)
os.environ['CLEARML_AUTH_TOKEN']=p['token']
os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008'
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
os.environ['CLEARML_CACHE_DIR']='/collector-work/cache'
from clearml import Task
t=Task.get_task(task_id='18abed2123c14d63ac411ec7ea6ba611');t.reload()
assert str(t.status)=='completed','Do not collect an in-progress/failed/stopped task as completed'
sys.path.insert(0,str(__import__('pathlib').Path(p['collector']).parent))
sys.argv=[p['collector'],'--release',p['release'],'--release-sha256',p['release_SHA'],'--submission',p['submission'],'--submission-sha256',p['submission_SHA'],'--output',p['output']]
runpy.run_path(p['collector'],run_name='__main__')
"""
name='rbf-teacher3407-original-final-collector-once-20261101'
args=['docker','run','-i','--name',name,'--restart=no','--pull=never','--read-only','--user='+str(os.getuid())+':'+str(os.getgid()),'--mount','type=bind,src='+str(root)+',dst='+str(base)+',readonly','--mount','type=bind,src='+str(work)+',dst=/collector-work','--mount','type=bind,src='+str(output)+',dst='+str(base/'terminal-collection-output'),'-e','TMPDIR=/collector-work/tmp','--entrypoint=python',image,'-B','-c',bootstrap]
with (root/'final-collector-launch.json').open('x') as f:json.dump(dict(**record,command=args,container_name=name,credentials_in_arguments_or_saved_input=False),f,indent=2)
secret=dict(token=p['token'],collector=str(base/p['collector']),release=str(base/p['release']),release_SHA=record['release_SHA'],submission=str(base/p['submission']),submission_SHA=record['submission_SHA'],output=str(base/'terminal-collection-output/attempt-once'))
with (root/'final-collector.stdout.log').open('xb') as stdout,(root/'final-collector.stderr.log').open('xb') as stderr:
 result=subprocess.run(args,input=json.dumps(secret).encode(),stdout=stdout,stderr=stderr)
state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
out=dict(at=datetime.datetime.now().astimezone().isoformat(),collector_exit_code=result.returncode,container={k:state[k] for k in ['Id','Image','State','RestartCount']},output_root=str(output/'attempt-once'),original_collector_unmodified=True,numeric_oracles_reexecuted=False,task_mutated=False,automatic_retry=False,full_teacher_scientific_acceptance=False)
with (root/'final-collector-exit.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out));raise SystemExit(result.returncode)
'''

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execute',action='store_true');args=ap.parse_args()
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.get_task(task_id=TASK);task.reload()
    observation=dict(at=datetime.datetime.now().astimezone().isoformat(),task_id=task.id,status=str(task.status),execute_requested=args.execute,actual_collection_started=False,no_future_checks_scheduled=True)
    with (P/'collection-readiness-observations.jsonl').open('a') as f:f.write(json.dumps(observation)+'\n')
    if not args.execute or str(task.status)!='completed':
        print(json.dumps(observation));raise SystemExit(0)
    initial=json.loads((P/'preflight-result.json').read_bytes())
    bound=json.loads((P/'bound-original-inputs-result.json').read_bytes())
    assert initial['actual_container_exit_code']==0 and bound['exit']==0
    assert initial['remote_stage']==bound['remote_stage']==ROOT
    pins=dict(initial['source_files']);assert not set(pins).intersection(bound['added_sources']);pins.update(bound['added_sources'])
    prefix=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher3407-3090-optimized-restart-20261029')
    auth=Session().add_auth_headers({})['Authorization'];assert auth.startswith('Bearer ')
    payload=dict(task_id=TASK,status=str(task.status),pins=pins,collector=str(prefix/'collect_optimized_remaining45.py'),release=str(prefix/'dispatch/release.json'),submission=str(prefix/'dispatch/replace-state.json'),artifact_sizes=[a.size for a in task.artifacts.values()],token=auth.split(' ',1)[1])
    marker=P/'final-collector-local-once-request.json'
    with marker.open('x') as f:json.dump(dict(task_id=TASK,automatic_retry=False,actual_completed_observation=observation),f,indent=2)
    # Secrets exist only in the SSH/container stdin streams, never a saved request.
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (P/'final-collector-remote-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,credentials_in_saved_input=False),f,indent=2)
    assert r.returncode==0,r.stderr
    print(r.stdout)
