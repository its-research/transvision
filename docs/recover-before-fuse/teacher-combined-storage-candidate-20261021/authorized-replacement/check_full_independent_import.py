"""Import-only isolation check; no real teacher database is opened."""
import hashlib,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P/'full-independent-runtime'
DENY=('/Volumes/Data/','/Users/lbin/transvision/docs/recover-before-fuse/teacher-authorized-restart-20261011/')
def audit(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  path=str(args[0]);assert not path.startswith(DENY),'unexpected original source/data access: '+path
sys.addaudithook(audit);sys.path.insert(0,str(ROOT))
import verify_portable_sequence_targets_candidate as verifier
trajectory,bind=verifier.load_oracles()
import portable_sequence_factors_candidate,relocated_references,join_portable_sequence_targets_candidate
assert verifier.TASK_ID=='75f081a82a3a4d4eb115437c2e27e69c'
readiness=json.loads((P/'full-independent-entry-readiness.json').read_text())
for name,row in readiness['files'].items():
 path=ROOT/name;assert path.stat().st_size==row['bytes'] and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
report={'all_oracles_and_factor_entry_imported':True,'original_source_and_external_data_access_denied':True,'runtime_dependency_file_count':len(readiness['files']),'teacher_database_opened':False,'remote_environment_admitted':False,'real_sequence_reports':0,'scientific_acceptance':False}
(P/'full-independent-import-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
