"""Use restored112 for the pending one-shot source import, never numerical work."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import sys

P=Path(__file__).resolve().parent
L=P.parent
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse')
HOST='lbin@10.100.35.112'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
REMOTE='/home/lbin/rbf-teacher-source-load-restored-20261027T1246'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',HOST,'python3','-']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def remote(code):
    r=subprocess.run(SSH,input=code,text=True,capture_output=True)
    assert r.returncode==0,r.stderr[-2000:]
    return json.loads(r.stdout)
def main():
    route=json.loads((D/'resource-routing-current.json').read_bytes())
    assert route['SSH112_current_dispatch_allowed'] and not route['SSH112_temporary_hardware_defer']['contact_and_dispatch_deferred']
    state_path=L/'publication-and-submission.json';old=state_path.read_bytes();state=json.loads(old)
    assert state['stage']=='publication_full_readback_passed' and not state['execution_count_consumed'] and not state.get('execution_task_id')
    auth=json.loads((L/'human-authorization.json').read_bytes())
    assert auth['approved'] and auth['execution_count']==1 and auth['scope']=='publish_overlay_and_one_Linux_source_load_only'
    assert auth['direct_human_reply']=='批准发布并做一次Linux加载准入'
    assets={'overlay.tar.gz':Path(state['readback_path']),
            'base.tar':D/'teacher-a100-numeric-migration-20261026/inputs.tar',
            'approved-load-child.py':P/'approved-load-child.py',
            'run_112_source_load_only.py':P/'run_112_source_load_only.py'}
    assert sha(assets['overlay.tar.gz'])==auth['overlay_sha256']=='9d32aa0b5cb45f41b874820cc7fc5526187c719f48ccb608ea86f7f588179c49'
    assert sha(assets['base.tar'])=='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
    assert sha(assets['approved-load-child.py'])=='398e2377a6e7662b06b60c84d6433737a07f49e9ee40a11423302aad0edf7a28'
    pins={n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in assets.items()}
    prepare="""from pathlib import Path
import json,subprocess,shutil,os
root=Path(%r);assert shutil.disk_usage(root.parent).free>1024**3
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert gpu=='GPU-68c03b8c-acc3-421c-0e7a-8da0bb9ad3fa'
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
identity=subprocess.check_output(['docker','image','inspect',%r,'--format','{{.Id}}'],text=True).strip();assert identity==%r
root.mkdir(exist_ok=False)
print(json.dumps({'root':str(root),'GPU_UUID':gpu,'image_ID':identity,'uid':os.getuid(),'gid':os.getgid(),'free_bytes':shutil.disk_usage(root).free}))
"""%(REMOTE,IMAGE,IMAGE)
    admitted=remote(prepare);save(P/'remote-prepare.json',admitted)
    manifest={'at':datetime.datetime.now().astimezone().isoformat(),'source_load_authority':auth['direct_human_reply'],
              'latest_host_authority':'112已联通，可以继续使用','route_choice':'Existing CPU/Linux load-only scope on restored112; four-card3090 dispatch is superseded for this execution.',
              'route_change_inferred_from_explicit_host_restoration':True,'source_overlay_unchanged':True,
              'approved_child_source_unchanged':True,'actual_new_host_entry_and_assets':pins,'remote_root':REMOTE,
              'image_ID':IMAGE,'numeric_execution_authorized':False,'teacher_switch_authorized':False,'execution_count':1,'automatic_retry':False}
    save(P/'restored112-route-execution-binding.json',manifest)
    for name,path in assets.items():
        subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ConnectTimeout=10',str(path),HOST+':'+REMOTE+'/'+name],check=True)
    checks=remote("""from pathlib import Path
import json,hashlib
r=Path(%r);pins=%r
for n,p in pins.items():assert (r/n).stat().st_size==p['bytes'] and hashlib.sha256((r/n).read_bytes()).hexdigest()==p['sha256']
print(json.dumps({'all_transferred_asset_full_SHA_passed':True,'files':pins}))
"""%(REMOTE,pins));save(P/'remote-input-full-readback.json',checks)
    save(P/'publication-and-submission-before112-route.json',json.loads(old))
    assert state_path.read_bytes()==old
    state.update(stage='execution_started_SSH112',execution_count_consumed=True,execution_route='SSH112',
                 route_execution_binding=str(P/'restored112-route-execution-binding.json'),
                 actual_host_entry_sha256=pins['run_112_source_load_only.py']['sha256'])
    temp=state_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_path)
    print(json.dumps({'assets_full_SHA_verified_on112':True,'once_execution_consumed':True,'starting_source_load_only':True}),flush=True)
    execute="""from pathlib import Path
import json,subprocess,hashlib
root=Path(%r)
args=['docker','run','--rm','--pull=never','--gpus','all','--network','none','--user',%r,'--env','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,src='+str(root)+',dst=/work','--workdir','/work',%r,'python','/work/run_112_source_load_only.py']
r=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
(root/'container.stdout.log').write_text(r.stdout);(root/'container.stderr.log').write_text(r.stderr)
files={}
for name in ('source-load-admission.json','failure.json','import-0.log','import-1.log','container.stdout.log','container.stderr.log'):
 p=root/name
 if p.is_file():files[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
print(json.dumps({'exit_code':r.returncode,'files':files,'command':args,'GPU_compute_processes_after':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()}))
"""%(REMOTE,str(admitted['uid'])+':'+str(admitted['gid']),IMAGE)
    receipt=remote(execute);save(P/'remote-terminal-and-output-manifest.json',receipt)
    outputs=P/'collected';outputs.mkdir()
    for name,pin in receipt['files'].items():
        subprocess.run(['scp','-q','-o','BatchMode=yes',HOST+':'+REMOTE+'/'+name,str(outputs/name)],check=True)
        assert (outputs/name).stat().st_size==pin['bytes'] and sha(outputs/name)==pin['sha256']
    state=json.loads(state_path.read_bytes());state.update(stage='execution_SSH112_terminal_full_readback',execution_exit_code=receipt['exit_code'],execution_collected_path=str(outputs))
    temp=state_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_path)
    assert receipt['exit_code']==0,'source-load failure retained; no automatic retry'
    result=json.loads((outputs/'source-load-admission.json').read_bytes())
    assert result['source_load_passed'] and len(result['producers'])==2 and not result['full46_numeric_accepted']
    assert result['actual_host_entry_sha256']==pins['run_112_source_load_only.py']['sha256']
    print(json.dumps({'source_load_passed':True,'both_producers_loaded':True,'all_outputs_full_SHA_readback':True,'full46_numeric_accepted':False,'3090_execution_will_not_be_duplicated':True}),flush=True)

if __name__=='__main__':main()
