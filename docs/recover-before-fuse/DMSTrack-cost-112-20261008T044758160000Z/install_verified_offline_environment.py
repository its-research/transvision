import pathlib,json,hashlib,subprocess
stage=pathlib.Path(__file__).parent;receipt=json.loads((stage/'offline-package-download-completed.json').read_text());lock=stage/'environment-lock-v3.txt';assert hashlib.sha256(lock.read_bytes()).hexdigest()==receipt['original_lock_SHA'];w=stage/'pinned-offline-package-download'
for name,r in receipt['files'].items():p=w/name;assert p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
root=pathlib.Path('/home/lbin/Desktop/rbf-native-public-methods/DMSTrack-d3b9949-20261007');env=root/'native-env-offline-restored-20261008';assert not env.exists()
try:
 subprocess.run(['/home/lbin/miniconda3/envs/py37/bin/python','-m','venv',str(env)],check=True,timeout=120)
 exe=str(env/'bin/python')
 with (root/'offline-restoration-install.log').open('x') as log:
  subprocess.run([exe,'-m','pip','install','--no-index','--no-deps','--no-build-isolation','--find-links',str(w),'-r',str(lock)],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
 actual=subprocess.check_output([exe,'-m','pip','freeze','--all'],text=True,timeout=60);assert sorted(actual.splitlines())==sorted(lock.read_text().splitlines()),'original complete version lock mismatch'
 subprocess.run([exe,'-m','pip','check'],check=True,timeout=60)
 assert hashlib.sha256(pathlib.Path(exe).read_bytes()).hexdigest()=='86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f'
 (root/'environment-lock-v3.txt').write_bytes(lock.read_bytes())
 (stage/'offline-restored-environment-admission.json').write_text(json.dumps({'python':exe,'site_packages':str(env/'lib/python3.7/site-packages'),'full_original_version_lock_equal':True,'python_SHA_match':True,'pip_check_passed':True,'old_failed_environment_preserved':True,'science_started':False}))
except BaseException as e:
 (stage/'offline-install-failure.json').write_text(json.dumps({'error':str(e),'type':type(e).__name__,'partial_preserved':True}));raise
