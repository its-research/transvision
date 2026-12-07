"""Read complete remote output bytes; incomplete producer is never accepted."""
import json,subprocess,sys,hashlib,datetime
from pathlib import Path
root=Path(__file__).resolve().parent;seed=int(sys.argv[1]);assert seed in (1337,2027,3407)
s=json.loads((root/f'seed{seed}-full-real-row-CUDA-batch-cache-request.json').read_text())
remote=r'''
import json,sys,hashlib
from pathlib import Path
s=json.load(sys.stdin);root=Path(s['output'])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
if not (root/'receipt.json').is_file():
 progress=[]
 for file in sorted(root.glob('sequence-*.jsonl')):
  # Read a bounded tail; ignore the final incomplete buffered JSON record.
  with file.open('rb') as f:
   f.seek(max(0,file.stat().st_size-65536));lines=f.read().split(b'\n')
  last=None
  for line in reversed(lines[:-1]):
   try:last=json.loads(line);break
   except (ValueError,UnicodeDecodeError):continue
  progress.append({'file':file.name,'bytes':file.stat().st_size,'mtime_UTC_epoch':file.stat().st_mtime,'last_visible_row':None if last is None else last['row'],'sequence_id':None if last is None else last['sequence_id']})
 print(json.dumps({'state':'failure_artifact_present' if (root/'failure.json').exists() else 'complete_receipt_not_yet_available','accepted':False,'sequence_files':len(progress),'partial_output_progress':progress,'visible_row_lower_bound':sum(x['last_visible_row']+1 for x in progress if x['last_visible_row'] is not None),'partial_outputs_are_not_independent_acceptance':True}));raise SystemExit(0)
receipt=json.loads((root/'receipt.json').read_text());assert receipt['seed']==s['seed'] and receipt['rows']==s['expected_rows'] and len(receipt['sequences'])==32
files={}
for r in receipt['sequences']:
 p=root/r['path'];assert p.parent==root and p.is_file() and not p.is_symlink() and sha(p)==r['sha256'];files[r['path']]={'sha256':r['sha256'],'bytes':p.stat().st_size}
for path,digest in receipt['input_sha256'].items():assert sha(Path(path))==digest
print(json.dumps({'state':'complete_remote_bytes_read','receipt':receipt,'receipt_sha256':sha(root/'receipt.json'),'plan_sha256':sha(root/'plan.json'),'files':files,'independent_numeric_accepted':False}))
'''
remote=remote.replace('s=json.load(sys.stdin)','s='+repr(s))
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3','-'],input=remote,text=True,capture_output=True,timeout=300)
if p.returncode:raise RuntimeError(p.stderr)
b=json.loads(p.stdout);b['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
path=root/f'seed{seed}-CUDA-output-readback-current.json';path.write_text(json.dumps(b,indent=2)+'\n')
print(json.dumps({k:b[k] for k in ('state','checked_at')},sort_keys=True))
if b['state']=='complete_remote_bytes_read':
 q=root/f'seed{seed}-independent-CUDA-numeric-request-template.json';v=json.loads(q.read_text());v.update(CUDA_receipt_sha256=b['receipt_sha256'],CUDA_plan_sha256=b['plan_sha256'],ready_to_execute=True);q.write_text(json.dumps(v,indent=2)+'\n')
