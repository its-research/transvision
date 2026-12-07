"""Read existing CPU audit state and receipts; never launch or retry a process."""
import argparse,base64,datetime,hashlib,json,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REMOTE=r'''
import sys,json,hashlib,base64
from pathlib import Path
s=json.load(sys.stdin);root=Path(s['stage_root']);assert root.parent==Path.home()/'rbf-independent-native-20261011' and not root.is_symlink()
p=root/'independent-launch.json'
if not p.exists():print(json.dumps({'state':'not_launched','task_id':s['task_id']}));sys.exit()
d=json.loads(p.read_text());assert d['task_id']==s['task_id']
pid=d.get('supervisor_pid');stat=Path('/proc')/str(pid)/'stat'
live=bool(pid and stat.exists() and stat.read_text().split()[21]==d.get('supervisor_start_ticks'))
out={'launch':d,'supervisor_verified_live':live,'task_id':s['task_id'],'files':{}}
for name in ['acceptance-receipt.json','failure.json','failed-rows.jsonl']:
 f=root/'independent-numeric'/name
 if f.exists():
  assert not f.is_symlink();raw=f.read_bytes();out['files'][name]={'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
  if name.endswith('.json'):assert len(raw)<8*1024**2;out['files'][name]['base64']=base64.b64encode(raw).decode()
log=root/'independent-process.log'
if log.exists():
 with log.open('rb') as f:f.seek(max(0,log.stat().st_size-8192));out['log_tail']=f.read().decode(errors='replace')
print(json.dumps(out))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('seed',type=int,choices=[1337,2027,3407]);seed=ap.parse_args().seed
 staged=json.loads((ROOT/f'seed{seed}-independent-input-SSH112-staged.json').read_text());job=json.loads((ROOT/'submission.json').read_text())['jobs'][str(seed)]
 req={'stage_root':staged['stage_root'],'task_id':job['task_id']}
 p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(req),text=True,capture_output=True,timeout=60)
 if p.returncode:raise RuntimeError(p.stderr[-2000:])
 out=json.loads(p.stdout);out['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();out['checkpoint_independently_accepted']=False
 for name,f in out.get('files',{}).items():
  if 'base64' in f:
   raw=base64.b64decode(f.pop('base64'));assert hashlib.sha256(raw).hexdigest()==f['sha256'] and len(raw)==f['bytes'];f['content']=json.loads(raw)
 receipt=out.get('files',{}).get('acceptance-receipt.json',{}).get('content')
 if out.get('launch',{}).get('state')=='completed' and out['launch'].get('exit_code')==0 and receipt:
  b=json.loads((ROOT/f'seed{seed}-checkpoint-SSH112-readback.json').read_text())
  assert b['task_id']==job['task_id'] and b['all_registered_bytes_independently_read'] and b['receipt_checkpoint_plan_archive_bindings_verified']
  expected=next(x for x in json.loads((ROOT/'SSH112-full-input-memory-preflight.json').read_text())['jobs'] if x['seed']==seed)
  assert expected['all_original_shard_SHA_verified'] and receipt['rows']==expected['rows_loaded']
  assert receipt['checkpoint_sha256']==b['registered_artifacts']['checkpoint']['sha256']
  assert receipt['seed']==seed and receipt['full_independent_numeric_pass'] and receipt['numeric_failed_rows']==0
  assert len(receipt['sequences'])==len({x['sequence_id'] for x in receipt['sequences']})==32
  assert receipt['source_sha256']==staged['tool_sha256']['verify_native_checkpoint_relocated.py']
  assert receipt['unchanged_reference_sha256']==staged['tool_sha256']['reference.py']
  assert receipt['atol']==receipt['rtol']==1e-4
  assert 'failure.json' not in out['files'] and out['files']['failed-rows.jsonl']['bytes']==0
  out['checkpoint_independently_accepted']=True
 out['full_online_RBF_accepted']=False;out['paper_metrics_complete']=False
 (ROOT/f'seed{seed}-independent-SSH112-status.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
