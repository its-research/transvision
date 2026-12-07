import pathlib,json,hashlib,shutil,ast
root=pathlib.Path(__file__).resolve().parent
base=root.parent/'seed2027-rerun-acceptance-20261008/rank2-eta-package-20261019'
p=root/'paired-linux-package-v2';p.mkdir(exist_ok=True)
helpers=['conditional_container_supervisor_candidate.py','conditional_container_wall_guard_candidate.py','exact_container_wall_guard.py','eta_guard_observation_candidate.py','durable_eta_log_candidate.py','conditional_eta_extension_candidate.py','storage_stage_eta_candidate.py','shared_storage_supervisor_candidate.py','shared_storage_lease_candidate.py']
for n in helpers:shutil.copyfile(base/n,p/n)
for n in ['paired_real_replay.py','restricted_children.cpp','runtime-package-manifest.json','real2027-plan.json','real2027-inputs/sequence0002-events.json','real2027-inputs/sequence0002-frozen-logits.json']:
 (p/n).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(root/n,p/n)
q=json.loads((base/'qualification-contract.json').read_text());q['eta_extension']['attempt_id']='rbf-recovery2027-paired-replay-v2-20261019'
(p/'qualification-contract.json').write_text(json.dumps(q,indent=2))
(p/'job.py').write_text('''import sys,json,pathlib,hashlib,os,subprocess,runpy
r=pathlib.Path('/job');request=json.loads(sys.stdin.buffer.readline(1048576))
for n,h in request['source_pins'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
assert os.sched_getaffinity(0)=={0}
c=pathlib.Path('/sys/fs/cgroup');assert int((c/'memory.max').read_text())==2147483648 and int((c/'memory.swap.max').read_text())==0
assert os.environ['CUDA_VISIBLE_DEVICES']==''
subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','/job/restricted_children.cpp','-o','/output/native.so'],check=True,timeout=30)
assert hashlib.sha256(pathlib.Path('/output/native.so').read_bytes()).hexdigest()=='145e76be1440b44c507c46e92fb2aef4547a1632e4d1136afa17bb9a63de171d'
runpy.run_path('/job/paired_real_replay.py',run_name='__main__')
''')
s=(root.parent/'seed2027-rerun-acceptance-20261008/semantic-runtime-input-mountfix-package-20261019/harness.py').read_text()
a=s.index(" '--mount','type=bind,src='+str(r/'namespace')")
b=s.index(" '--entrypoint'",a)
s=s[:a]+''' '--mount','type=bind,src=/home/lbin/rbf-recovery2027-threaded-runtime-20261019/runtime,dst=/runtime,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-raw-binding-20261019/output,dst=/raw,readonly',
 '--mount','type=bind,src=/home/lbin/rbf-recovery2027-context-binding-20261019/output,dst=/context,readonly',
'''+s[b:]
s=s.replace("'--env','OPENBLAS_NUM_THREADS=1'","'--env','TMPDIR=/output','--env','OPENBLAS_NUM_THREADS=1'")
(p/'harness.py').write_text(s)
for f in p.rglob('*.py'):ast.parse(f.read_text())
pins={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest() for f in p.rglob('*') if f.is_file() and f.name!='source-pins.json'}
(p/'source-pins.json').write_text(json.dumps(pins,indent=2))
print(len(pins),'pinned files; package ready for guard validation, not deployed')
