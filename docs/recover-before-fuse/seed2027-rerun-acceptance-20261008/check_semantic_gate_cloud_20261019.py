from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
from clearml import Task
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');a=p/'semantic-original-gates-local-audit-20261019.json';v=json.loads(a.read_bytes());t=Task.get_task(task_id=v['own_state_task_id']);assert str(t.status)=='completed'
artifacts={}
for name,spec in v['registered_artifacts_expected'].items():
 artifact=t.artifacts[name];assert artifact.hash==spec['sha256'] and artifact.size==spec['bytes'];artifacts[name]={'sha256':artifact.hash,'bytes':artifact.size}
r={'checked_at':datetime.now(timezone.utc).isoformat(),'task_id':t.id,'status':str(t.status),'registered_artifacts':artifacts,'original_cloud_gate_passed':True,'local_gate_evidence_sha256':hashlib.sha256(a.read_bytes()).hexdigest(),'no_mutation':True,'scientific_acceptance':False}
with (p/'semantic-original-gates-cloud-audit-20261019.json').open('x') as f:json.dump(r,f,indent=2)
print(json.dumps(r))
