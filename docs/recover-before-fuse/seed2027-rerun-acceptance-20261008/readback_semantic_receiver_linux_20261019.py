import json,hashlib,subprocess,shlex,base64,sys
from pathlib import Path
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');launch=json.loads((p/'semantic-receiver-linux-launch-20261019.json').read_bytes())
code=r'''
import json,hashlib,base64,subprocess
from pathlib import Path
r=Path('/home/lbin/rbf-semantic-receiver-controls-20261019');names=['output/result.json','output/terminal.json','output/eta.jsonl','supervision/input-admission.json','supervision/supervisor-terminal.json','shared-resource-admission.json','shared-resource-terminal.json'];cid=(r/'supervision/owned-container-id').read_text().strip();d=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0];pins=json.loads((r/'source-pins.json').read_bytes());slot=Path('/home/lbin/rbf-shared-forest-teacher-storage-slot');assert not (slot/'active.json').exists();release=[json.loads(f.read_bytes()) for f in slot.glob('released-*.json') if json.loads(f.read_bytes())['attempt']==str(r)];assert len(release)==1
print(json.dumps(dict(files={n:base64.b64encode((r/n).read_bytes()).decode() for n in names},docker={k:d[k] for k in ['Id','State','HostConfig','Mounts','Image']},source_pins={n:hashlib.sha256((r/n).read_bytes()).hexdigest() for n in pins},slot_release=release[0])))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],capture_output=True,text=True,check=True,timeout=30);v=json.loads(r.stdout);assert v['source_pins']==launch['source_pins'];raw={n:base64.b64decode(b) for n,b in v.pop('files').items()};d={n:json.loads(b) for n,b in raw.items() if not n.endswith('jsonl')};result=d['output/result.json'];assert result['passed']==1208 and result['real_semantic_database_audits']==0;assert d['output/terminal.json']['result_sha256']==hashlib.sha256(raw['output/result.json']).hexdigest();assert v['docker']['State']['ExitCode']==0 and not v['docker']['State']['Running'] and not v['docker']['State']['OOMKilled'];h=v['docker']['HostConfig'];assert h['NetworkMode']=='none' and h['Memory']==h['MemorySwap']==2147483648 and h['CpusetCpus']=='0' and h['NanoCpus']==1000000000;assert d['supervision/input-admission.json']['guard_ready_before_request'] is True
sys.path.insert(0,str(p.parent/'teacher-compact-storage-20261014'));from durable_eta_log_candidate import digest
prior='0'*64
for i,line in enumerate(raw['output/eta.jsonl'].splitlines(),1):
 item=json.loads(line);claimed=item.pop('sha256');assert digest(item)==claimed and item['previous_sha256']==prior and item['sequence']==i and item['attempt_id']=='rbf-semantic-receiver-controls-20261019';prior=claimed
assert item['record']['completed']==1208 and item['record']['outcome']=='completed'
v.update(files=d,file_sha256={n:hashlib.sha256(b).hexdigest() for n,b in raw.items()},eta_chain_verified=True,software_controls_passed=1208,real_semantic_database_audits=0,full_forest_accepted=False)
with (p/'semantic-receiver-linux-independent-readback-20261019.json').open('x') as f:json.dump(v,f,indent=2)
print(json.dumps(dict(software_controls_passed=1208,peak=result['memory_peak_bytes'],exit=0,full_forest_accepted=False)))
