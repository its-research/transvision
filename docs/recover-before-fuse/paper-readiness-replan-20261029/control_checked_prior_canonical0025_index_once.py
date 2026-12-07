"""Metadata-only original checked_prior and source-aware index consumer on112."""
from pathlib import Path
import argparse
import base64
import json
import shlex
import subprocess

P = Path(__file__).absolute().parent
D = P / 'blanket-approved-remote-dispatch-20261101'
REMOTE = r'''
from pathlib import Path
import json,sys,base64,hashlib,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0025-checked-prior-evidence-stage-20261102');B=Path('/Volumes/Data/test/recover-before-fuse')
rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');namespace=root/'mirror';inside=namespace/rel
receipt=(root/'receipt.json').read_bytes();assert hashlib.sha256(receipt).hexdigest()=='16e8ebb859bf5358275b5840af45f1709919dd75416a07b8adf5779b6e70be82'
r=json.loads(receipt);assert r['file_count']==50 and r['file_bytes']==663660 and r['all_saved_files_SHA_rechecked_after_whole_transfer'] is True
for row in r['files']:
 q=Path(row['mirrored_path']);raw=q.read_bytes();assert len(raw)==row['reference']['bytes'] and hashlib.sha256(raw).hexdigest()==row['reference']['sha256']
adapter=inside/'checked_prior_and_canonical0025_index_adapter.py';out=root/'index-output'
if p['mode']=='preflight':
 raw=base64.b64decode(p['adapter'],validate=True)
 with adapter.open('xb') as f:f.write(raw)
 out.mkdir()
 for q in [inside/'0025-index-join-on112-20261102',inside/'0025-canonical-final-join-20261102',namespace/'source-freezes',namespace/'teacher1337-0025-single-pass-repair-terminal-collection-20261101/readback']:q.mkdir(parents=True,exist_ok=True)
else:
 proof=json.loads((out/'adapter-preflight.json').read_bytes());assert proof['original_checked_prior_passed'] is True and proof['index_not_written'] is True
 assert hashlib.sha256(adapter.read_bytes()).hexdigest()==proof['adapter_SHA256']
 assert not (out/'original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json').exists()
marker=root/('index-'+p['mode']+'-start.json')
with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),mode=p['mode'],numeric_or_model_execution=False),f)
cmd=['docker','run','--name','rbf0025-canonical-index-'+p['mode']+'-20261102','--restart=no','--pull=never','--gpus','all','--read-only','--network=none','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--mount','type=bind,src='+str(namespace)+',dst='+str(B)+',readonly','--mount','type=bind,src='+str(out)+',dst='+str(B/rel/'0025-index-join-on112-20261102'),'--mount','type=bind,src=/home/lbin/rbf0025-final-canonical-join-candidate-20261102,dst='+str(B/rel/'0025-canonical-final-join-20261102')+',readonly','--mount','type=bind,src=/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace/source-freezes,dst='+str(B/'source-freezes')+',readonly','--mount','type=bind,src=/home/lbin/rbf-original1337-first0025-cache-numeric-20261030-transport-repair-20261101,dst='+str(B/'teacher1337-0025-single-pass-repair-terminal-collection-20261101/readback')+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-u']
if p['mode']=='preflight':
 code="""
from pathlib import Path
import sys,json,hashlib,copy,datetime
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(P))
import checked_prior_and_canonical0025_index_adapter as m
o=m.load_original();prior=o.checked_prior(m.PRIOR,m.PRIOR_SHA);assert prior['full_scoped_qualified_sequences']==16
m.adapted_join(o)
proof=json.loads(m.PROOF.read_bytes());actual_out=m.OUT;fixture=actual_out/'controls-fixture';fixture.mkdir();m.OUT=fixture
value=dict(kind='canonical0025_index_consumer_receipt_v1',sequence='0025',seed=1337,events=172,observations=3936,factor_rows=3936,teacher_model_improvement_labels=proof['labels'],target_report=str(m.REPORT),target_report_SHA=proof['target_report_SHA256'],original_factor_report=proof['original_factor_report'],canonical_source_numeric_factor_join=dict(path=str(m.PROOF),sha256=m.PROOF_SHA),legacy_headers_rewritten=False,Mac_payload_currentness_verified=False)
path=fixture/'canonical0025-index-receipt.json';path.write_text(json.dumps(value));m.validate_canonical_index_receipt(path)
cases=[('sequence','wrong'),('seed',3407),('events',171),('factor_rows',0),('teacher_model_improvement_labels',0),('target_report_SHA','0'*64),('legacy_headers_rewritten',True),('Mac_payload_currentness_verified',True)]
rejected=[]
for key,val in cases:
 changed=copy.deepcopy(value);changed[key]=val;path.write_text(json.dumps(changed))
 try:m.validate_canonical_index_receipt(path)
 except (AssertionError,KeyError,ValueError):rejected.append(key)
 else:raise AssertionError('tamper accepted:'+key)
path.write_text(json.dumps(value));m.OUT=actual_out
result=dict(at=datetime.datetime.now().astimezone().isoformat(),adapter_SHA256=m.sha(Path(m.__file__)),original_checked_prior_passed=True,original_checked_prior_unmodified=True,prior_sequences=16,original_index_AST_reverse_passed=True,positive_canonical_receipt_passed=True,mutation_rejections=rejected,index_not_written=True,numeric_or_model_executed=False)
with (actual_out/'adapter-preflight.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
"""
 cmd+=['-c',code]
else:cmd+=[str(B/rel/'checked_prior_and_canonical0025_index_adapter.py')]
run=subprocess.run(cmd,capture_output=True,text=True)
with (root/('index-'+p['mode']+'-execution.json')).open('x') as f:json.dump(dict(exit=run.returncode,stdout=run.stdout,stderr=run.stderr),f)
assert run.returncode==0,run.stderr
print(run.stdout)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['preflight', 'execute-index-once'], required=True)
    args = ap.parse_args()
    payload = dict(mode=args.mode,
                   adapter=base64.b64encode((P/'checked_prior_and_canonical0025_index_adapter.py').read_bytes()).decode())
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                        'python3 -B -c '+shlex.quote(REMOTE)], input=json.dumps(payload),
                       capture_output=True,text=True,timeout=120)
    out = D / ('0025-original-checked-prior-'+args.mode+'-execution-20261102.json')
    with out.open('x') as f:
        json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f)
    assert r.returncode == 0, r.stderr
    print(r.stdout)


if __name__ == '__main__':
    main()
