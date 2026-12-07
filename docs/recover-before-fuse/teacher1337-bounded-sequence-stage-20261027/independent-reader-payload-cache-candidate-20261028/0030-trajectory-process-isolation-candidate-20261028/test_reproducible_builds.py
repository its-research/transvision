"""Regenerate candidate source and controls in disposable local fixtures only."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shutil,subprocess,sys,tempfile
P=Path(__file__).resolve().parent;O=P.parent/'first0030-complete-numeric-preparation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
with tempfile.TemporaryDirectory(prefix='fixture-reproducible-build-',dir=P) as t:
 root=Path(t);old=root/'first0030-complete-numeric-preparation';old.mkdir();target=root/'candidate';target.mkdir()
 for name in ('control_first0030_once.py','collect_first0030_once.py','run_first0030_complete_cache_candidate.py','first0030-complete-cache-candidate-contract.json'):shutil.copyfile(O/name,old/name)
 for name in ('build_one_time_route.py','build_collector.py','prepare_candidate.py','trajectory_worker.py','isolated_trajectory_bridge.py'):shutil.copyfile(P/name,target/name)
 for name in ('build_one_time_route.py','build_collector.py','prepare_candidate.py'):
  r=subprocess.run([sys.executable,str(target/name)],capture_output=True,text=True,timeout=15);assert r.returncode==0,(name,r.stderr)
 for name in ('control_isolated_0030_once.py','collect_isolated_0030_once.py','run_first0030_isolated_trajectory_candidate.py','candidate-contract.json'):
  assert (target/name).read_bytes()==(P/name).read_bytes(),name
assert not any((P/(x+'-local-once-request.json')).exists() for x in ('stage','preflight','numeric'))
out=P/'reproducible-source-route-controls.json';v={'at':datetime.now().astimezone().isoformat(),'generated_files':['control_isolated_0030_once.py','collect_isolated_0030_once.py','run_first0030_isolated_trajectory_candidate.py','candidate-contract.json'],'all_generated_bytes_match':True,'all_controls_local_fixture_only':True,'no_remote_stage':True,'no_numeric_execution':True,'no_authorization_forged':True}
with out.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps({'path':str(out),'sha256':sha(out),'generated_byte_equal':True}))
