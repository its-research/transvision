import json,subprocess,sys,time
from pathlib import Path
p=Path(__file__).resolve().parent
state=p/'retry-workflow-status.json'
def save(stage,**kwargs):
 state.write_text(json.dumps(dict(stage=stage,updated_at=time.time(),scientific_acceptance=False,**kwargs),indent=2)+'\n')
save('transferring')
a=subprocess.run([sys.executable,'-u',str(p/'transfer_semantic_inputs_ssh112.py'),'--execute'])
if a.returncode:
 save('transfer_failed',returncode=a.returncode);sys.exit(a.returncode)
save('independent_full_SHA_readback',ETA='unknown: complete stored set must be read')
b=subprocess.run([sys.executable,'-u',str(p/'readback_actual_transfer.py')])
save('byte_transfer_and_readback_completed' if b.returncode==0 else 'readback_failed',returncode=b.returncode)
sys.exit(b.returncode)
