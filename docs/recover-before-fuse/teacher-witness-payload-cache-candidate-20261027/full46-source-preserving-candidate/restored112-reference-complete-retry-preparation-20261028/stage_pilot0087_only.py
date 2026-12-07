"""Stage the complete0087 input and future invocation. No numerical execution."""
from pathlib import Path
import datetime
import hashlib
import json
import subprocess
import tarfile

P=Path(__file__).resolve().parent
Q=P/'pilot0087-prepared'
HOST='lbin@10.100.35.112'
REMOTE='/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028'
FROZEN='/home/lbin/rbf-teacher-source-load-restored-20261027T1246'
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')

def remote(code):
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',HOST,'python3','-'],input=code,text=True,capture_output=True)
    assert r.returncode==0,r.stderr[-1800:]
    return json.loads(r.stdout)

def main():
    Q.mkdir(exist_ok=False)
    manifest=P/'entry/candidate-input-manifest.json';data=json.loads(manifest.read_bytes())
    row=next(r for r in data['rows'] if r['sequence_id']=='0087')
    assert row['serialized_counts']['events']==20 and row['serialized_counts']['labels']==17307
    archive=Path(row['archive_path']);assert archive.stat().st_size==row['archive_bytes'] and sha(archive)==row['archive_sha256']
    space=json.loads((P/'46-sequence-working-storage-admission-plan.json').read_bytes())
    selected=next(r for r in space['rows'] if r['sequence']=='0087')
    assert selected['fits_current_observed_disk'] and not selected['already_active_A100_sequence_preserved']
    files={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in (P/'entry').iterdir() if p.is_file()}
    assert len(files)==9 and files['run_mixed_teacher_numeric.py']['sha256']=='300276af188ba8d0e2647ab09d0be67920915740fd22a08baee3deb48b9e2dfd'
    plan={'sequence':'0087','events':20,'labels':17307,'source_task':row['source_task'],'artifact':row['artifact'],
          'archive_bytes':row['archive_bytes'],'archive_sha256':row['archive_sha256'],
          'manifest_sha256':sha(manifest),'entry_files':files,'image_ID':IMAGE,
          'planned_required_free_bytes':selected['planned_required_free_bytes'],
          'remaining_disk_reserve_bytes':selected['remaining_disk_reserve_bytes'],
          'original_model_or_algorithm_budgets_changed':False,'semantic_ATOL_RTOL':[1e-8,1e-8],
          'factor_ATOL_RTOL':[1e-4,1e-4],'no_added_CPU_memory_thread_caps':True,
          'full46_required':True,'full46_accepted':False}
    plan['planned_required_free_bytes']+=187955348
    save(Q/'pilot-plan.json',plan)
    paths={'entry/'+n:P/'entry'/n for n in files}
    paths.update({'pilot-plan.json':Q/'pilot-plan.json','pilot0087_entry.py':P/'pilot0087_entry.py',
                  'archives/'+row['source_task']+'/'+row['artifact']+'.tar.gz':archive})
    paths.update({'references/'+f.name:f for f in (P/'references').iterdir() if f.is_file()})
    assert len(paths)==23
    pins={n:{'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in paths.items()}
    package=Q/'pilot-transport.tar.gz'
    with tarfile.open(package,'w:gz',compresslevel=1) as t:
        for name,path in sorted(paths.items()):
            info=t.gettarinfo(str(path),arcname=name);assert info.isfile()
            info.uid=info.gid=1000;info.uname=info.gname='';info.mtime=0;info.mode=0o644
            with path.open('rb') as f:t.addfile(info,f)
    assert sha(archive)==row['archive_sha256']
    package_sha=sha(package)
    prepare="""from pathlib import Path
import json,shutil,subprocess,os
r=Path(%r);assert shutil.disk_usage(r.parent).free>%r
image=subprocess.check_output(['docker','image','inspect',%r,'--format','{{.Id}}'],text=True).strip();assert image==%r
r.mkdir(exist_ok=False)
print(json.dumps({'root':str(r),'free_bytes':shutil.disk_usage(r).free,'uid':os.getuid(),'gid':os.getgid(),'image_ID':image}))
"""%(REMOTE,plan['planned_required_free_bytes'],IMAGE,IMAGE)
    prepared=remote(prepare);save(Q/'remote-prepare.json',prepared)
    subprocess.run(['scp','-q','-o','BatchMode=yes',str(package),HOST+':'+REMOTE+'/pilot-transport.tar.gz'],check=True)
    unpack="""from pathlib import Path,PurePosixPath
import hashlib,json,tarfile
r=Path(%r);p=r/'pilot-transport.tar.gz';pins=%r
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
assert sha(p)==%r
seen=set()
with tarfile.open(p) as t:
 for m in t:
  n=PurePosixPath(m.name);assert m.isfile() and not n.is_absolute() and '..' not in n.parts and m.name in pins and m.name not in seen
  pin=pins[m.name];assert m.size==pin['bytes'];dest=r/m.name;dest.parent.mkdir(parents=True,exist_ok=True)
  h=hashlib.sha256();count=0
  with t.extractfile(m) as src,dest.open('xb') as out:
   for b in iter(lambda:src.read(1024**2),b''):h.update(b);out.write(b);count+=len(b)
  assert count==pin['bytes'] and h.hexdigest()==pin['sha256'] and sha(dest)==pin['sha256'];seen.add(m.name)
assert seen==set(pins) and sha(p)==%r
assert not (r/'human-authorization.json').exists() and not (r/'execution-started.json').exists()
print(json.dumps({'package_full_SHA_verified':True,'all_member_bytes_and_SHA_verified':True,'members':pins,'numeric_execution':False}))
"""%(REMOTE,pins,package_sha,package_sha)
    readback=remote(unpack);save(Q/'remote-stage-full-readback.json',readback)
    cmd=['docker','run','--detach','--name','rbf-teacher-numeric0087-reference-complete-20261028','--restart=no','--pull=never',
         '--gpus','all','--network','none','--user',str(prepared['uid'])+':'+str(prepared['gid']),
         '--env','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,src='+REMOTE+',dst=/numeric',
         '--mount','type=bind,src='+FROZEN+',dst=/frozen,readonly','--workdir','/numeric',IMAGE,'python','/numeric/pilot0087_entry.py']
    execution={'at':datetime.datetime.now().astimezone().isoformat(),'remote_root':REMOTE,
        'command':cmd,'package_bytes':package.stat().st_size,'package_sha256':package_sha,
        'entry_sha256':sha(P/'pilot0087_entry.py'),'plan_sha256':sha(Q/'pilot-plan.json'),
        'authorization_scope':'teacher3407_complete_sequence0087_independent_numeric_once',
        'staging_complete':True,'execution_authorized':False,'container_created':False,
        'original_archive_preserved':str(archive),'numeric_work_started':False,
        'launch_gates':['Direct human once-only numerical approval distinct from completed source loading.',
                        'Fresh112 memory/disk/image/GPU observation; no added caps.',
                        'FreshA100 artifacts and recent process/log checks; do not start if0087 is already completed or active.',
                        'No source archive, live process or failed output deletion.'],
        'collection_required':'Full numeric report, execution/resource/command/binding/terminal receipts and logs; exact remote/local SHA, provenance and original per-value tolerance. A platform exit0 alone is insufficient.',
        'full46_goal_unchanged':True,'automatic_retry':False}
    save(Q/'prepared-execution.json',execution)
    print(json.dumps({'staging_complete':True,'all12_members_full_SHA':True,'package_bytes':package.stat().st_size,
                      'package_sha256':package_sha,'numerical_entry_sha256':execution['entry_sha256'],
                      'numeric_work_started':False}),flush=True)

if __name__=='__main__':main()
