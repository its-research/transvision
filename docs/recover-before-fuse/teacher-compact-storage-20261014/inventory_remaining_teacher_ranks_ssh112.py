"""Stream only the six un-inventoried registered teacher archives.

No extraction, collection, model-reference export, GPU use or numerical claim.
128GiB bounds decoded stream traffic per archive, not scratch allocation. The
existing 16GiB source-database scratch admission remains unchanged.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
RANKS=(1,2,3,4,5,7)
REMOTE='/home/lbin/rbf-teacher-remaining-archive-inventory-20261015'


def programs():
    source=HERE.parent/'seed2027-rerun-acceptance-20261008/inventory_registered_ranks_ssh112.py'
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='f8fb4a737073218bfbed3d54656a8f56a3c8c1a1900d463c550723e0a57b35dd'
    spec=importlib.util.spec_from_file_location('qualified_disk_free_inventory_supervisor',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    job=module.JOB
    old='assert sorted(x[\'rank\'] for x in results)==list(range(8))'
    assert job.count(old)==1
    job=job.replace(old,"assert sorted(x['rank'] for x in results)==[1,2,3,4,5,7]")
    assert job.count('max_unpacked_bytes=16*1024**3')==1
    job=job.replace('max_unpacked_bytes=16*1024**3','max_unpacked_bytes=128*1024**3')
    checkpoint="result['rank']=artifact['rank'];results.append(result)"
    assert job.count(checkpoint)==1
    job=job.replace(checkpoint,checkpoint+"""
 encoded=json.dumps(result,indent=2).encode()
 existing=sum(f.stat().st_size for f in Path('/output').glob('rank-*.json'))
 assert existing+len(encoded)<1024**2
 with Path('/output/rank-'+str(result['rank'])+'.json').open('xb') as saved:saved.write(encoded)
""")
    final="data=json.dumps(result,indent=2).encode();assert len(data)<1024**2"
    assert job.count(final)==1
    job=job.replace(final,"data=json.dumps(result,indent=2).encode();assert len(data)+sum(f.stat().st_size for f in Path('/output').glob('rank-*.json'))<1024**2")
    job=job.replace("'full_forest_accepted':False", "'full_forest_accepted':False,'full_teacher_target_acceptance':False,'scope':'six remaining registered teacher archive inventories only; no database extraction'")
    supervisor=module.SUPERVISOR
    anchor='assert not root.exists() and not root.is_symlink()'
    assert supervisor.count(anchor)==1
    guard="""assert not Path('/proc/940420').exists(),'native commit reader still active'
prior=Path('/home/lbin/rbf-teacher-rank6-native-commit-only-20261015')
assert json.loads((prior/'supervisor-terminal.json').read_bytes())['returncode']==0
assert hashlib.sha256((prior/'output/native-commit.json').read_bytes()).hexdigest()=='f6f4220caa8ec0cbeae90c62787406fe86512c548657bd913940d6dd69073588'
"""
    supervisor=supervisor.replace(anchor,anchor+'\n'+guard)
    # This field describes stream volume only: no decoded database is saved.
    assert supervisor.count("'max_unpacked_bytes_per_rank':16*1024**3")==1
    supervisor=supervisor.replace("'max_unpacked_bytes_per_rank':16*1024**3", "'max_streamed_unpacked_bytes_per_rank':128*1024**3,'database_extraction_permitted':False,'source_database_scratch_cap_unchanged':16*1024**3")
    compile(job,'inventory_job.py','exec');compile(supervisor,'inventory_supervisor','exec')
    return module,job,supervisor


def main():
    out=HERE/'remaining-teacher-archive-inventory-launch-20261015.json'
    if out.exists():raise FileExistsError('prior launch preserved; inspect its handle')
    module,job,supervisor=programs()
    from clearml import Task
    from clearml.backend_api.session import Session
    coverage_raw=(HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes()
    assert hashlib.sha256(coverage_raw).hexdigest()=='276f8179f5a0dbff39a791f3563eb0a2a0a82575581aed8bcbac0505ec799e84'
    coverage=json.loads(coverage_raw);task=Task.get_task(task_id=coverage['task_id'])
    assert str(task.status)=='completed'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256']==coverage['recipe_sha256']
    plan=json.loads(task.get_parameters()['General/plan'])
    canonical=json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    assert hashlib.sha256(canonical).hexdigest()==coverage['recipe_sha256']
    artifacts=[]
    for rank in RANKS:
        artifact=task.artifacts['replay-rank'+str(rank)]
        expected=coverage['registered_artifacts']['replay-rank'+str(rank)]
        assert (artifact.hash,artifact.size)==(expected['sha256'],expected['bytes'])
        artifacts.append(dict(rank=rank,url=artifact.url,**expected))
    files={'job.py':job}
    directory=HERE.parent/'teacher-storage-candidate-20261014'
    for name in ('inventory_archive.py','stream_archive.py'):files[name]=(directory/name).read_text()
    assert hashlib.sha256(files['inventory_archive.py'].encode()).hexdigest()=='32296affc8a2d9715c749a664a52af4fa5f7f4396d865a106c6a35a92fc595c5'
    token=Session().token
    payload={'root':REMOTE,'name':Path(REMOTE).name,'image':module.IMAGE,'files':{n:{'text':v,'sha256':hashlib.sha256(v.encode()).hexdigest()} for n,v in files.items()},'request':{'task_id':task.id,'artifacts':artifacts,'token':token}}
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(supervisor)],input=json.dumps(payload),text=True,capture_output=True,timeout=30)
    record={'returncode':result.returncode,'stdout':result.stdout.replace(token,'[REDACTED]'),'stderr':result.stderr.replace(token,'[REDACTED]'),'task_id':task.id,'ranks':list(RANKS),'compressed_bytes_to_stream':sum(a['bytes'] for a in artifacts),'decoded_stream_volume_cap_per_rank':128*1024**3,'persistent_archive_bytes':0,'extraction_permitted':False,'source_database_scratch_cap_unchanged':16*1024**3,'supervisor_sha256':hashlib.sha256(supervisor.encode()).hexdigest(),'job_sha256':hashlib.sha256(job.encode()).hexdigest(),'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'remote_root':REMOTE,'scientific_acceptance':False,'full_teacher_target_acceptance':False}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
