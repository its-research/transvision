"""Build only; never submit, enqueue, import runtime code, or touch live sources."""
import ast,base64,hashlib,json,pathlib,zlib

ROOT=pathlib.Path(__file__).resolve().parent
BASE=ROOT.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/registered-bootstrap.py'
BASE_SHA='e8614dafd2a918a8c447f45572fababc00ed3ab3c0d1a6afe2643dac6d0e736b'
HELPER='''
def check_restart_resources(base,plan):
 import subprocess,datetime,shutil
 expected=plan['threaded_optimization']['expected_GPU_UUIDs']
 assert isinstance(expected,list) and len(expected)==4 and len(set(expected))==4
 result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
 rows=[tuple(s.strip() for s in line.split(',')) for line in result.stdout.splitlines() if line.strip()]
 assert len(rows)==4 and all(len(row)==4 for row in rows)
 assert {row[0] for row in rows}==set(expected),'physical GPU binding changed'
 assert all('A100' in row[1] for row in rows),'four A100 GPUs required'
 processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
 occupied=[line for line in processes.stdout.splitlines() if line.strip()]
 assert not occupied,'existing compute process present; preserve tasks and reject new replay'
 cgroup={}
 for name in ('cpu.max','memory.max','memory.swap.max','memory.current'):
  p=Path('/sys/fs/cgroup')/name
  cgroup[name]=p.read_text().strip() if p.exists() else None
 report={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'GPUs':rows,'compute_processes':occupied,'CPU_affinity':sorted(os.sched_getaffinity(0)),'cgroup':cgroup,'meminfo':Path('/proc/meminfo').read_text(),'disk_free_bytes':shutil.disk_usage(base).free,'CPU_RAM_caps_added':False,'performance_isolation_proven':False}
 write(base/'restart-resource-observation.json',report)
 return report

def install_threaded_candidate(base,plan):
 import subprocess
 assert plan['world_size']==4
 assert plan['threaded_optimization']['source_sha256']=={k:v['sha256'] for k,v in OPTIMIZATION.items()}
 threads=plan['threaded_optimization']['threads_per_rank']
 assert isinstance(threads,list) and len(threads)==4 and all(type(n) is int and 1<=n<=64 for n in threads)
 # All preconditions are checked before changing this new task's unpacked source.
 target=base/'source/transvision/models/event_track_v2x';prepared=[]
 for name,spec in OPTIMIZATION.items():
  p=target/name
  if name=='recovery_off_tracking.py':assert sha(p)=='4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
  else:assert not p.exists(),('unexpected existing optimization module',name)
  raw=zlib.decompress(base64.b64decode(spec['data']));assert hashlib.sha256(raw).hexdigest()==spec['sha256']
  prepared.append((p,raw))
 for p,raw in prepared:p.write_bytes(raw)
 library=base/'threaded-restricted-children.so'
 command=['g++','-O3','-std=c++17','-shared','-fPIC','-pthread',str(target/'restricted_children.cpp'),'-o',str(library)]
 subprocess.run(command,check=True)
 version=subprocess.run(['g++','--version'],check=True,capture_output=True,text=True).stdout
 write(base/'threaded-source-manifest.json',{'sources':plan['threaded_optimization']['source_sha256'],'library_sha256':sha(library),'compile_command':command,'compiler':version,'threads_per_rank':threads,'CPU_RAM_caps_added':False,'scientific_configuration_unchanged':True})

'''

def build():
    raw=BASE.read_bytes();assert hashlib.sha256(raw).hexdigest()==BASE_SHA
    source=raw.decode();manifest=json.loads((ROOT/'combined-overlay-manifest.json').read_text())
    payload={}
    for name,digest in manifest['files'].items():
        data=(ROOT/'combined-overlay'/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest
        payload[name]={'sha256':digest,'data':base64.b64encode(zlib.compress(data)).decode()}
    source=source.replace('def work(rank,base_raw,plan):',
        'OPTIMIZATION='+repr(payload)+'\n'+HELPER+'def work(rank,base_raw,plan):',1)
    needle=' import torch,numpy as np\n'
    assert source.count(needle)==1
    source=source.replace(needle,
        " os.environ['RBF_THREADED_ACTION_LIBRARY']=str(Path(base_raw)/'threaded-restricted-children.so')\n"
        " os.environ['RBF_THREADED_ACTION_THREADS']=str(plan['threaded_optimization']['threads_per_rank'][rank])\n"+needle,1)
    needle="  roots=[q.parent for q in (base/'cache').rglob('manifest.json')"
    assert source.count(needle)==1
    source=source.replace(needle,
        "  install_threaded_candidate(base,plan)\n"
        "  task.upload_artifact('threaded-source-manifest',artifact_object=base/'threaded-source-manifest.json',wait_on_upload=True)\n"+needle,1)
    needle="  torch.multiprocessing.spawn(work,args=(str(base),plan),nprocs=plan['world_size'],join=True)"
    assert source.count(needle)==1
    source=source.replace(needle,
        "  check_restart_resources(base,plan)\n"
        "  task.upload_artifact('restart-resource-observation',artifact_object=base/'restart-resource-observation.json',wait_on_upload=True)\n"+needle,1)
    ast.parse(source)
    # Prove original functions except work/main are unchanged, and remove injected
    # statements to prove the two modified function bodies preserve frozen logic.
    original={n.name:n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef)}
    candidate={n.name:n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)}
    for name,node in original.items():
        other=candidate[name]
        if name=='work':other.body=other.body[2:]
        if name=='main':
            block=next(n for n in other.body if isinstance(n,ast.Try))
            block.body=[n for n in block.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and (isinstance(n.value.func,ast.Name) and n.value.func.id in ('install_threaded_candidate','check_restart_resources') or isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='upload_artifact' and n.value.args and isinstance(n.value.args[0],ast.Constant) and n.value.args[0].value in ('threaded-source-manifest','restart-resource-observation')))]
        assert ast.dump(node,include_attributes=False)==ast.dump(other,include_attributes=False),name
    target=ROOT/'four-GPU-restart-candidate-bootstrap.py';target.write_text(source)
    plan=json.loads((ROOT/'real2027-plan.json').read_text())
    before=json.loads(json.dumps(plan));plan['world_size']=4
    plan['bootstrap_sha256']=hashlib.sha256(source.encode()).hexdigest()
    plan['threaded_optimization']={'source_sha256':manifest['files'],'threads_per_rank':None,'expected_GPU_UUIDs':None}
    changes={k for k in set(before)|set(plan) if before.get(k)!=plan.get(k)}
    assert changes=={'world_size','bootstrap_sha256','threaded_optimization'}
    (ROOT/'four-GPU-restart-candidate-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    receipt={'baseline_bootstrap_sha256':BASE_SHA,'candidate_bootstrap_sha256':plan['bootstrap_sha256'],
             'original_function_AST_preserved_except_explicit_injection':True,
             'plan_changed_keys':sorted(changes),'scientific_configuration_and_inputs_unchanged':True,
             'threads_per_rank_selected':False,'submitted':False,'runtime_qualified':False,
             'remaining':['complete real paired acceptance','thread selection','fresh physical resource admission','Linux candidate entry validation']}
    (ROOT/'four-GPU-restart-candidate-build.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))

if __name__=='__main__':build()
