"""Transfer the prepared lightweight controller and start it once on SSH112."""
from pathlib import Path
import base64
import json
import shlex
import subprocess

D = Path(__file__).resolve().parent
remote = r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,datetime
from clearml import Task
payload=json.load(sys.stdin)
raw=base64.b64decode(payload['controller'],validate=True)
compile(raw,'unit9_chain_controller_20261110.py','exec')
r=Path('/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109')
assert not (r/'unit9-chain-launch.once.json').exists()
assert not (r/'unit9-chain-controller.once.json').exists()
# Validate the collection interface against preserved accepted unit8 evidence.
prior=Path('/home/lbin/rbf-V2V-unit8-static-candidate-preparation-20261107/registered-terminal-readback-20261109T094611')
transport=prior/'registered-readback.json'
assert hashlib.sha256(transport.read_bytes()).hexdigest()=='868ceb9fb5f27c2acf0e3c6f45b608320efae5b4136d7907cecf09cf05ae53a9'
terminal=json.loads((prior/'unit8-independent-terminal').read_bytes())
complete_path=prior/'unit8-unit8-complete.json'
complete=json.loads(complete_path.read_bytes())
proof=prior/'unit8-collection--independent-output-prefilter--unit8-six-checks-terminal-full-readback.json'
assert hashlib.sha256(proof.read_bytes()).hexdigest()=='a75541bd5b899dc7525a9463bf1f8fe9203f6f84d4d88a7b05621d306e672a11'
assert terminal['original_six_checks_and_terminal_SHA_passed'] is True
assert terminal['receipt_SHA256']==hashlib.sha256(complete_path.read_bytes()).hexdigest()
assert complete['producer_task_id']==terminal['producer_task_id']
assert complete['receipt_SHA256']==hashlib.sha256(proof.read_bytes()).hexdigest()
assert json.loads(proof.read_bytes())['complete_unit8_six_independent_checks_passed'] is True
inventory=json.loads((prior/'unit8-native-full-SHA-inventory').read_bytes())
checked=0
for item in inventory['files']:
 if item['bytes']<=2*1024**2:
  p=prior/('unit8-'+item['path'].replace('/','--'))
  assert p.stat().st_size==item['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
  checked+=1
task=Task.get_task(task_id='d3a1c0f3992548e28ec09dca460e069d')
assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()=='301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd'
assert str(task.status) in ('queued','in_progress','completed')
p=r/'unit9_chain_controller_20261110.py'
with p.open('xb') as f:f.write(raw)
digest=hashlib.sha256(p.read_bytes()).hexdigest()
launch=dict(at=datetime.datetime.now().astimezone().isoformat(),producer_task_id=task.id,controller_SHA256=digest,parent_registered_collection_interface_verified=True,parent_small_inventory_links_verified=checked,scientific_dispatcher_SHA256='bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af',scientific_tasks_on_ClearML_four_card_workers=True,controller_only_on112=True,automatic_retry=False)
with (r/'unit9-chain-launch.once.json').open('x') as f:json.dump(launch,f,indent=2)
with (r/'unit9-chain-controller.log').open('x') as log:
 child=subprocess.Popen([sys.executable,'-u','-B',str(p)],cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
launch.update(pid=child.pid,producer_status=str(task.status),producer_worker=task.data.to_dict().get('last_worker'),producer_artifacts=list(task.artifacts))
with (r/'unit9-chain-controller-process.json').open('x') as f:json.dump(launch,f,indent=2)
print(json.dumps(launch))
'''
command = "env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/lbin/rbf-clearml-sdk215-site-20261104 CLEARML_LOG_LEVEL=ERROR python3 -c " + shlex.quote(remote)
result = subprocess.run(
    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "lbin@10.100.35.112", command],
    input=json.dumps({"controller": base64.b64encode((D / "unit9_chain_controller_on112.py").read_bytes()).decode()}),
    capture_output=True, text=True,
)
if result.returncode:
    print(result.stderr)
    raise SystemExit(result.returncode)
with (D / "chain-launch-on112.json").open("x") as stream:
    stream.write(result.stdout)
print(result.stdout)
