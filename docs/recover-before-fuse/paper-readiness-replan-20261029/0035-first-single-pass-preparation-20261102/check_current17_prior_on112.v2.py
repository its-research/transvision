"""Read-only original checked_prior on current17 evidence. No cohort write or numerics."""
from pathlib import Path
import subprocess,shlex,json
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import json,subprocess,datetime
root=Path('/home/lbin/rbf-current17-checked-prior-preflight-for0035-v2-20261102');root.mkdir(exist_ok=False)
old=json.loads(subprocess.check_output(['docker','inspect','rbf0025-canonical-index-execute-index-once-20261102'],text=True))[0]
assert old['State']['Status']=='exited' and old['State']['ExitCode']==0
assert old['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert len(old['Mounts'])==5 and all(m['Type']=='bind' and m['Source'].startswith('/home/lbin/rbf') for m in old['Mounts'])
code=r"""
from pathlib import Path
import json,sys,hashlib,datetime
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(P))
source=P/'join_collected_teacher1337_receipt.py';assert hashlib.sha256(source.read_bytes()).hexdigest()=='1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
import join_collected_teacher1337_receipt as m
prior=P/'0025-index-join-on112-20261102/original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json'
value=m.checked_prior(prior,'39162df8ecc3300f230cef679db29f9f73399f264f30b0815fbcbc8c2456e580')
assert value['full_scoped_qualified_sequences']==17 and value['full_scoped_qualified_events']==2228
assert value['full_scoped_qualified_labels']==1755866 and value['factor_qualified_rows']==54627
row=next(r for r in value['rows'] if r['sequence']=='0035');assert row['scoped_target_report_joined'] is False and row['factor_parity_accepted'] is False
assert value['full46_accepted'] is False and value['priority_training_admitted'] is False
result=dict(at=datetime.datetime.now().astimezone().isoformat(),original_checked_prior_passed=True,original_checked_prior_source_SHA256='1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3',prior_SHA256='39162df8ecc3300f230cef679db29f9f73399f264f30b0815fbcbc8c2456e580',complete_sequences=17,events=2228,labels=1755866,factor_rows=54627,new0035_not_yet_qualified=True,index_written=False,numeric_or_model_reexecuted=False,all_old_evidence_mounts_readonly=True)
Path('/preflight/original17-checked-prior.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
"""
compile(code,'prior-read-only-container','exec')
cmd=['docker','run','--name','rbf-current17-prior-preflight-0035-v2-20261102','--restart=no','--pull=never','--gpus','all','--read-only','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000']
for m in old['Mounts']:cmd+=['--mount','type=bind,src='+m['Source']+',dst='+m['Destination']+',readonly']
cmd+=['--mount','type=bind,src='+str(root)+',dst=/preflight','--entrypoint','python',old['Image'],'-B','-c',code]
r=subprocess.run(cmd,capture_output=True,text=True)
(root/'execution.json').write_text(json.dumps(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
assert r.returncode==0,r.stderr
print(r.stdout)
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],text=True,capture_output=True,timeout=90)
with (H/'current17-checked-prior-preflight-v2-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
with (H/'current17-checked-prior-preflight-v2-on112.json').open('x') as f:f.write(r.stdout)
print(r.stdout)
