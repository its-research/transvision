from pathlib import Path
import sys,json,hashlib
from datetime import datetime,timezone
root=Path('/Volumes/Data/test/recover-before-fuse');f=root/'source-freezes/rbf-final-refit-full-forest-independent-CPU-v4-receipt-rows-20261004';sys.path.insert(0,str(f))
from final_cache203 import CacheAdmission
from rbf_final_refit_forest_binding import source_gate
binding=source_gate();checkpoint=root/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint';a=CacheAdmission(2027,checkpoint)
tree=root/'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py';assert hashlib.sha256(tree.read_bytes()).hexdigest()=='24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008/semantic-original-input-admission-20261019.json')
v=dict(checked_at=datetime.now(timezone.utc).isoformat(),frozen_driver_source_binding=binding,cache_binding=a.binding,final_model_binding=a.final_model_binding,metadata_frames=len(a.frames),sequences=len(a.events),events=sum(map(len,a.events.values())),root_tree_oracle_sha256=hashlib.sha256(tree.read_bytes()).hexdigest(),original_CacheAdmission_passed=True,local_input_metadata_only=True,remote_environment_qualified=False,real_semantic_database_audits=0,full_forest_accepted=False)
with p.open('x') as s:json.dump(v,s,indent=2)
print(json.dumps(v))
