"""One isolated offline import retry; execute only with the exact human grant."""
from pathlib import Path
import json,hashlib,subprocess,datetime,shutil
IMAGE='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
CANDIDATE_SHA='4b9a2b8355d4e443ac6ff2539ad48d20c386b59c5bd239d9e6b661518f63a1f6'
LOCK_SHA='7eeefd71fe823064b1d0384910a4c8dc4396b78b61b6da8641b520d204039c75'
WHEELS={'cryptography-46.0.3-cp311-abi3-manylinux_2_28_x86_64.whl':'a2c0cd47381a3229c403062f764160d57d4d175e022c1df84e168c6251a22eec','cffi-2.1.1-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl':'c1453022f490d2459a11819d83ad1d586e9ff65a12ac3e705ffebd46d3685dcf','pycparser-3.0-py3-none-any.whl':'b727414169a36b7d524c1c3e31839a521725078d7b2ff038656844266160a992'}
def authority(g):
 assert g['approved'] is True and g['scope']=='seed_resource_scan_offline_dependency_import_retry_once'
 assert g['entry_SHA256']==ENTRY_SHA and g['candidate_SHA256']==CANDIDATE_SHA and g['image']==IMAGE
 assert g['wheels']==WHEELS and g['requirements_lock_SHA256']==LOCK_SHA
 assert type(g['maximum_attempts']) is int and g['maximum_attempts']==1 and g['automatic_retry'] is False
 assert g['model_or_data_or_metric_execution_allowed'] is False and g['existing_environment_changes_allowed'] is False
 assert g['new_resource_limits_or_GPU_masks_allowed'] is False

def main(g):
 authority(g)
 old=Path('/home/lbin/rbf-seed-resource-scan-real-module-preflight-20261102');previous=json.loads((old/'execution.json').read_bytes());assert previous['exit']==1 and "No module named 'cryptography'" in previous['stderr']
 project=old/'project';manifest=json.loads((old/'source-manifest.json').read_bytes())
 for r in manifest:
  q=project/r['name'];assert not q.is_symlink() and q.stat().st_size==r['bytes'] and hashlib.sha256(q.read_bytes()).hexdigest()==r['sha256']
 assert hashlib.sha256((project/'tools/event_track_v2x/scan_paper_resources_seed_inputs_repetitions_candidate.py').read_bytes()).hexdigest()==CANDIDATE_SHA
 wheelhouse=Path('/home/lbin/rbf-seed-resource-scan-offline-module-repair-preparation-20261102/wheelhouse')
 for n,s in WHEELS.items():assert hashlib.sha256((wheelhouse/n).read_bytes()).hexdigest()==s
 assert hashlib.sha256((wheelhouse/'requirements.lock').read_bytes()).hexdigest()==LOCK_SHA
 mem={k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())};assert int(mem['MemAvailable'].split()[0])>2*1024**2 and shutil.disk_usage(old).free>1024**3
 root=Path('/home/lbin/rbf-seed-resource-scan-offline-import-retry-20261102');root.mkdir(exist_ok=False);(root/'tmp').mkdir();(root/'deps').mkdir();(root/'authorization.json').write_text(json.dumps(g,indent=2)+'\n')
 code=r"""
import subprocess,sys,json,importlib.util,platform,sqlite3
from pathlib import Path
p=subprocess.run([sys.executable,'-B','-m','pip','install','--no-index','--no-deps','--no-compile','--no-cache-dir','--require-hashes','--target','/control/deps','-r','/wheelhouse/requirements.lock'],capture_output=True,text=True)
Path('/control/pip.stdout.log').write_text(p.stdout);Path('/control/pip.stderr.log').write_text(p.stderr)
if p.returncode:raise SystemExit(p.returncode)
sys.path.insert(0,'/control/deps');sys.path.insert(0,'/project')
import cryptography,cffi,pycparser
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
for package in (cryptography,cffi,pycparser):assert Path(package.__file__).resolve().is_relative_to('/control/deps')
import _cffi_backend
assert Path(_cffi_backend.__file__).resolve().is_relative_to('/control/deps')
path=Path('/project/tools/event_track_v2x/scan_paper_resources_seed_inputs_repetitions_candidate.py');spec=importlib.util.spec_from_file_location('real_seed_scan_candidate',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert m.ROOT==Path('/project');m.PaperProtocol('spd','train').require_train();assert m.repeat_ids(dict(seed_inputs={},measurement_repetitions=3))==(1,2,3)
print(json.dumps(dict(actual_module_imported=True,Python=platform.python_version(),NumPy=sys.modules['numpy'].__version__,SQLite=sqlite3.sqlite_version,cryptography=cryptography.__version__,cffi=cffi.__version__,pycparser=pycparser.__version__,model_or_data_or_metric_execution=False,actual_compiled_numerical_operator_execution=False,full_runtime_or_scientific_acceptance=False)))
"""
 cmd=['docker','run','--name','rbf-seed-resource-scan-offline-import-retry-20261102','--gpus','all','--read-only','--mount','type=bind,src='+str(project)+',dst=/project,readonly','--mount','type=bind,src='+str(wheelhouse)+',dst=/wheelhouse,readonly','--mount','type=bind,src='+str(root)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python',IMAGE,'-B','-c',code]
 start=datetime.datetime.now().astimezone().isoformat();r=subprocess.run(cmd,capture_output=True,text=True);report=dict(started=start,ended=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,image=IMAGE,candidate_SHA256=CANDIDATE_SHA,dependency_install_isolated_target_only=True,existing_jobs_or_environment_modified=False,model_or_replay_attempt_used=False,automatic_retry=False)
 (root/'execution.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main(GRANT)
