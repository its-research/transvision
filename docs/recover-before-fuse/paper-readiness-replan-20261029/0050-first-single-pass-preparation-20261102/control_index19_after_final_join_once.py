"""Original checked_prior, canonical0050 index and fresh-process readback on112.
Hold before any index write until the completed source/numeric/factor join exists.
"""
from pathlib import Path
import json,base64,subprocess,shlex,datetime
H=Path(__file__).absolute().parent;P=H.parent
REMOTE=r'''
from pathlib import Path
import sys,json,hashlib,base64,datetime,subprocess,shutil
p=json.load(sys.stdin);oldroot=Path('/home/lbin/rbf0025-checked-prior-evidence-stage-20261102');canonical=Path('/home/lbin/rbf0050-canonical-source-join-db-binding-fix-preparation-20261102');proof=canonical/'complete-source-numeric-factor-join.json'
if not proof.is_file():print(json.dumps(dict(held=True,reason='completed0050 canonical source/numeric/factor join absent',index_written=False)));raise SystemExit(0)
assert hashlib.sha256(proof.read_bytes()).hexdigest()==p['proof_sha256'];assert len(proof.read_bytes())==p['proof_bytes']
old=json.loads(subprocess.check_output(['docker','inspect','rbf0035-index18-original-checked-prior-20261102'],text=True))[0]
assert old['State']['Status']=='exited' and old['State']['ExitCode']==0 and old['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
assert len(old['Mounts'])==8 and all(m['Type']=='bind' and m['Source'].startswith('/home/lbin/rbf') for m in old['Mounts'])
B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
root=Path('/home/lbin/rbf0050-index19-execution-20261102');root.mkdir(exist_ok=False);(root/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),proof_sha256=p['proof_sha256'],numeric_or_model_execution=False))+'\n')
namespace=root/'mirror';oldbase=next(Path(m['Source']) for m in old['Mounts'] if m['Destination']==str(B));shutil.copytree(oldbase,namespace,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
assert not any(q.is_symlink() for q in namespace.rglob('*'))
inside=namespace/rel
for name,pin in [('checked_prior_and_canonical0050_index_adapter.py','4f82bed6772a22ae9c8030525e574caf902e5787e6762de33a3f254158db87ee'),('0050-first-single-pass-preparation-20261102/join0050_canonical_source_receipt_db_binding_fix.py','bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd')]:
 raw=base64.b64decode(p['sources'][name],validate=True);assert hashlib.sha256(raw).hexdigest()==pin;q=inside/name;q.parent.mkdir(parents=True,exist_ok=True)
 with q.open('xb') as f:f.write(raw)
out=root/'output';out.mkdir()
extra=[(canonical,B/rel/'0050-canonical-final-join-20261102',True),(Path('/home/lbin/rbf-original1337-first0050-cache-numeric-20261031'),B/'teacher1337-first0050-terminal-collection-20261102/readback',True),(out,B/rel/'0050-index-join-on112-20261102',False)]
for _,dest,_ in extra:(namespace/dest.relative_to(B)).mkdir(parents=True,exist_ok=True)
def command(name,readonly_output=False):
 cmd=['docker','run','--name',name,'--gpus','all','--read-only','--user','1000:1000','--mount','type=bind,src='+str(namespace)+',dst='+str(B)+',readonly']
 for m in old['Mounts']:
  if m['Destination']!=str(B):cmd+=['--mount','type=bind,src='+m['Source']+',dst='+m['Destination']+',readonly']
 for src,dest,ro in extra:cmd+=['--mount','type=bind,src='+str(src)+',dst='+str(dest)+(',readonly' if ro or readonly_output else '')]
 return cmd+['--entrypoint','python',old['Image'],'-B','-c']
execute="""
import sys,hashlib
from pathlib import Path
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(P))
p=P/'checked_prior_and_canonical0050_index_adapter.py';assert hashlib.sha256(p.read_bytes()).hexdigest()=='4f82bed6772a22ae9c8030525e574caf902e5787e6762de33a3f254158db87ee'
import checked_prior_and_canonical0050_index_adapter as m
m.PROOF_SHA=sys.argv[1];m.main()
"""
r=subprocess.run(command('rbf0050-index19-original-checked-prior-20261102')+[execute,p['proof_sha256']],text=True,capture_output=True)
(root/'index-execution.json').write_text(json.dumps(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
if r.returncode:print(json.dumps(dict(failed=True,stage='index_execution',exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_root=str(root),automatic_retry=False)));raise SystemExit(0)
readback="""
from pathlib import Path
import sys,json,hashlib
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(P))
import checked_prior_and_canonical0050_index_adapter as m
m.PROOF_SHA=sys.argv[1];original=m.load_original();prior=original.checked_prior(m.PRIOR,m.PRIOR_SHA)
index=m.OUT/'original1337-nineteen-targets-nineteen-factors-current-source-join-20261102.json';sha=m.sha(index);value=original.checked_prior(index,sha);receipt=m.OUT/'canonical0050-index-receipt.json';m.validate_canonical_index_receipt(receipt)
proof=json.loads(m.PROOF.read_bytes());complete=[r for r in value['rows'] if r['scoped_target_report_joined'] and r['factor_parity_accepted']]
assert len(complete)==19 and sum(r['events'] for r in complete)==2514 and sum(r['original_final_model_forward_rows'] for r in complete)==60641
assert sum(r['teacher_model_improvement_labels'] for r in complete)==prior['full_scoped_qualified_labels']+proof['labels']==value['full_scoped_qualified_labels']
assert value['full_scoped_qualified_sequences']==19 and value['factor_qualified_sequences']==19
assert value['full_scoped_qualified_events']==2514 and value['factor_qualified_rows']==60641
before={r['sequence']:r for r in prior['rows']};after={r['sequence']:r for r in value['rows']}
for seq in before:
 if seq!='0050':assert before[seq]==after[seq]
assert value['full46_accepted'] is False and value['priority_training_admitted'] is False and value['full_A_K_complete'] is False
print(json.dumps(dict(original_checked_prior_passed_on_new19=True,index_SHA256=sha,prior18_unchanged=True,complete_sequences=19,events=2514,factors=60641,labels=value['full_scoped_qualified_labels'],remaining_sequences=27,full46_accepted=False,priority_training_admitted=False,model_or_numerical_oracles_reexecuted=False)))
"""
r=subprocess.run(command('rbf0050-index19-fresh-process-readback-20261102',True)+[readback,p['proof_sha256']],text=True,capture_output=True)
(root/'independent-index-readback-execution.json').write_text(json.dumps(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
if r.returncode:print(json.dumps(dict(failed=True,stage='index_readback',exit=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_root=str(root),automatic_retry=False)));raise SystemExit(0)
result=json.loads(r.stdout);(out/'index-independent-readback.json').write_text(json.dumps(result,indent=2)+'\n')
rows=[]
for q in sorted(out.iterdir()):
 assert q.is_file() and not q.is_symlink();b=q.read_bytes();rows.append(dict(name=q.name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
print(json.dumps(dict(held=False,failed=False,readback=result,files=rows,remote_root=str(root),automatic_retry=False)))
'''

def main():
 join=P/'0050-canonical-final-join-20261102';receipt=join/'complete-saved-SHA-readback.json'
 if not receipt.is_file():print(json.dumps(dict(held=True,reason='0050 completed canonical source join transport not present',index_written=False)));return
 seal=json.loads(receipt.read_bytes());assert seal['all_saved_bytes_SHA_verified_on112'] is True
 assert not (P/'0050-index-join-on112-20261102').exists(), 'preserve previous index attempt and readback'
 payload=dict(proof_sha256=seal['sha256'],proof_bytes=seal['bytes'],sources={n:base64.b64encode((P/n).read_bytes()).decode() for n in ['checked_prior_and_canonical0050_index_adapter.py','0050-first-single-pass-preparation-20261102/join0050_canonical_source_receipt_db_binding_fix.py']})
 r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True)
 out=P/'0050-index-join-on112-20261102';out.mkdir(exist_ok=False)
 with (out/'execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
 assert r.returncode==0,r.stderr
 response=json.loads(r.stdout)
 if response.get('failed') or response.get('held'):
  (out/'remote-failure-or-hold.json').write_text(json.dumps(response,indent=2)+'\n');raise SystemExit('preserve same attempt; do not automatically retry')
 for row in response['files']:
  assert Path(row['name']).name==row['name'];q=out/row['name'];q.write_bytes(base64.b64decode(row['data'],validate=True));row['data']=base64.b64encode(q.read_bytes()).decode()
 verify="import sys,json,base64,hashlib;p=json.load(sys.stdin)\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_index_files_full_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
 v=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(verify)],input=json.dumps(response),text=True,capture_output=True);assert v.returncode==0,v.stderr
 (out/'complete-saved-SHA-readback.json').write_text(v.stdout+'\n');print(json.dumps(dict(output=str(out),readback=response['readback'],full46_accepted=False)))
if __name__=='__main__':main()
