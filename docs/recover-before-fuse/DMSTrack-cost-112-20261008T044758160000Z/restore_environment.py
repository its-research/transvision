import pathlib,subprocess,json,hashlib,sys,shutil
root=pathlib.Path('/home/lbin/Desktop/rbf-native-public-methods/DMSTrack-d3b9949-20261007');py='/home/lbin/miniconda3/envs/py37/bin/python'
assert hashlib.sha256(pathlib.Path(py).read_bytes()).hexdigest()=='86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f'
assert shutil.disk_usage(root.parent).free>=20*1024**3
root.mkdir(exist_ok=False)
lock=pathlib.Path(__file__).parent/'environment-lock-v3.txt';raw=lock.read_bytes();assert hashlib.sha256(raw).hexdigest()=='f50729a5e8996dd7eda4c1780005e945a0a3b481d255ac6a2367ea5267fe7eb8'
try:
 subprocess.run([py,'-m','venv',str(root/'native-env')],check=True,timeout=120)
 exe=str(root/'native-env/bin/python')
 with (root/'restore-fixed-dependencies.log').open('x') as f:
  subprocess.run([exe,'-m','pip','install','--no-cache-dir','--no-deps','--extra-index-url','https://download.pytorch.org/whl/cpu','-r',str(lock)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)
 actual=subprocess.check_output([exe,'-m','pip','freeze','--all'],universal_newlines=True,timeout=60)
 assert sorted(actual.splitlines())==sorted(raw.decode().splitlines()), 'exact original package lock differs'
 (root/'environment-lock-v3.txt').write_bytes(raw)
 subprocess.run([exe,'-m','pip','check'],check=True,timeout=60)
 (root/'restored-environment-lock-admission.json').write_text(json.dumps({'exact_original_lock':True,'python_SHA_matches':True,'scientific_execution':False}))
except BaseException as e:
 (root/'restoration-environment-failure.json').write_text(json.dumps({'error':str(e),'type':type(e).__name__,'partial_preserved':True}));raise
