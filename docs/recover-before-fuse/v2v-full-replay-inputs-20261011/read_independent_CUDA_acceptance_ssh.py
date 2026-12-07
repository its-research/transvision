"""Read independent terminal receipt and rehash its complete evidence support."""
import datetime, hashlib, json, subprocess, sys
from pathlib import Path

root = Path(__file__).resolve().parent
seed = int(sys.argv[1])
assert seed in (1337, 2027, 3407)
spec = json.loads((root / f'seed{seed}-independent-CUDA-numeric-request-template.json').read_text())
records = [json.loads(p.read_text()) for p in root.glob(f'rbf-independent-cuda-{seed}-*.json')]
assert len(records) == 1 and records[0].get('exit_code') == 0
remote = r'''
import hashlib,json
from pathlib import Path
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
root=Path(SPEC['output']);p=root/'acceptance-receipt.json'
r=json.loads(p.read_text())
assert r['seed']==SPEC['provenance_args']['seed']
assert r['full_real_row_CUDA_numeric_pass'] is True and r['failed_rows']==0
assert r['no_Torch_imports'] is True and len(r['sequences'])==32
assert r['rows']==sum(s['rows'] for s in r['sequences'])==EXPECTED_ROWS
assert r['atol']==r['rtol']==1e-4
assert r['source_sha256']==VERIFIER_SHA
assert not (root/'failure.json').exists()
for path,digest in r['input_sha256'].items():assert sha(Path(path))==digest
errors=root/'failed-rows.jsonl';assert errors.stat().st_size==0
print(json.dumps(dict(receipt=r,receipt_sha256=sha(p),failed_rows_sha256=sha(errors),complete_support_rehashed=True)))
'''.replace('SPEC', repr(spec)).replace('EXPECTED_ROWS', str({1337:801957,2027:789401,3407:773396}[seed])).replace('VERIFIER_SHA', repr(records[0]['verifier_sha256']))
p = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3','-'],input=remote,text=True,capture_output=True,timeout=300)
assert p.returncode == 0, p.stderr
result=json.loads(p.stdout)
result.update(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),independent_numeric_accepted=True,full_forest_replay_accepted=False)
(root/f'seed{seed}-independent-CUDA-acceptance-readback-current.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(seed=seed,rows=result['receipt']['rows'],failed_rows=0,max_absolute_error=result['receipt']['max_absolute_error'],independent_numeric_accepted=True)))
