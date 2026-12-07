import sys,json,pathlib,hashlib,os,subprocess,runpy
r=pathlib.Path('/job');request=json.loads(sys.stdin.buffer.readline(1048576))
for n,h in request['source_pins'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
assert os.sched_getaffinity(0)=={0}
c=pathlib.Path('/sys/fs/cgroup');assert int((c/'memory.max').read_text())==2147483648 and int((c/'memory.swap.max').read_text())==0
assert os.environ['CUDA_VISIBLE_DEVICES']==''
subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-pthread','/job/restricted_children.cpp','-o','/output/native.so'],check=True,timeout=30)
assert hashlib.sha256(pathlib.Path('/output/native.so').read_bytes()).hexdigest()=='145e76be1440b44c507c46e92fb2aef4547a1632e4d1136afa17bb9a63de171d'
runpy.run_path('/job/paired_real_replay.py',run_name='__main__')
