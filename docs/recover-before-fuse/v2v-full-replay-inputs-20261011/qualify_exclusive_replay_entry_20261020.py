from pathlib import Path
import ast,json,base64,hashlib,subprocess,shlex,datetime
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/v2v-full-replay-inputs-20261011')
old=p/'audit_existing_exclusive_runtime_import_ssh.py';tree=ast.parse(old.read_text());manifest=ast.literal_eval(tree.body[0].value)
f=Path('/Users/lbin/transvision/transvision/models/event_track_v2x/paper_runtime_selection.py');raw=f.read_bytes()
payload={'manifest':manifest,'selector':base64.b64encode(raw).decode(),'selector_sha256':hashlib.sha256(raw).hexdigest()}
payload['extra']={name:base64.b64encode(Path('/Users/lbin/transvision',name).read_bytes()).decode() for name in ['transvision/models/event_track_v2x/paper_resources.py','tools/event_track_v2x/persistent_mht_tracking.py']}
code='''
import sys,json,tempfile,os,hashlib,base64,subprocess
from pathlib import Path
p=json.load(sys.stdin);base=Path('/home/lbin/rbf-independent-native-20261011');source=base/'import-probe-dbaf7325'
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip(), 'preserve active workloads'
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with tempfile.TemporaryDirectory(prefix='rbf-exclusive-import-') as d:
 root=Path(d)
 for x in p['manifest']['files']:
  raw=(source/x['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==x['sha256'];target=root/x['path'];target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
 raw=base64.b64decode(p['selector']);assert hashlib.sha256(raw).hexdigest()==p['selector_sha256']
 (root/'transvision/models/event_track_v2x/paper_runtime_selection.py').write_bytes(raw)
 for name,encoded in p['extra'].items():
  target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(base64.b64decode(encoded))
 sys.path[:0]=[str(root),str(base/'cpu312-torch241/site')]
 from transvision.models.event_track_v2x.exclusive_paper_runtime import default_configuration
 from transvision.models.event_track_v2x.paper_runtime_selection import runtime,allocation_configuration
 c=default_configuration(allocation='bound');selected=runtime(c);config=allocation_configuration(c)
 from transvision.models.event_track_v2x.exclusive_paper_runtime import make_backend
 from transvision.models.event_track_v2x.paper_resources import database_inventory
 db=root/'control.sqlite';tracker=make_backend(db,'synthetic-control',c);dbsha=tracker.close();inventory=database_inventory(db,dbsha)
 assert inventory['file_bytes']>0
 actual=[]
 for name,m in sys.modules.copy().items():
  f=getattr(m,'__file__',None)
  if f and Path(f).is_file() and Path(f).is_relative_to(root):actual.append({'module':name,'path':str(Path(f).relative_to(root)),'sha256':hashlib.sha256(Path(f).read_bytes()).hexdigest()})
 for x in p['manifest']['files']:assert hashlib.sha256((source/x['path']).read_bytes()).hexdigest()==x['sha256']
 print(json.dumps({'backend':c['backend'],'runtime':selected.__name__,'configuration_type':type(config).__name__,'actual_imports':actual,'backend_created_closed_and_inventoried':True,'synthetic_database_sha256':dbsha,'added_source_sha256':{n:hashlib.sha256(base64.b64decode(b)).hexdigest() for n,b in p['extra'].items()},'original_source_unchanged':True,'full_replay_executed':False}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
out=p/'exclusive-replay-entry-Linux-control-20261020.json';assert not out.exists();record={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'selector_sha256':payload['selector_sha256'],'original_manifest_source_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'scope':'Temporary original namespace plus selector, resource reporter and plan-source file; synthetic backend initialization and close only; no model or event replay','full_runtime_qualified':False};out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
