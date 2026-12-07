"""Explicit once-only snapshot diagnostic; no full replay or existing task mutation."""
from pathlib import Path
import argparse,base64,datetime,hashlib,json,shlex,subprocess
HERE=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
REMOTE=r'''
from pathlib import Path
import json,sys,subprocess,hashlib,shutil,os,time,base64
p=json.load(sys.stdin);mode=p['mode'];root=Path('/home/lbin/rbf-original1337-event12-component34-snapshot-control-20261028')
old=Path('/home/lbin/rbf-original1337-first0030-cache-numeric-20261028');db=old/'output/verification/rbf-one-database-6s7_2_47/state.sqlite'
namespace=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace');image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(path,v):
 with path.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
active=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
resource={'at':time.time(),'disk_free_bytes':shutil.disk_usage(root.parent).free,'MemAvailable':mem['MemAvailable'],'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'active_containers':active,'new_resource_caps':False,'no_new_decoded_database':True,'full_replay_8GiB_reserve_unchanged':True}
if mode=='resources':print(json.dumps(resource));raise SystemExit(0)
if mode=='collect':
 state=json.loads(subprocess.check_output(['docker','inspect',root.name],text=True))[0]
 result={'at':time.time(),'state':state['State'],'container_ID':state['Id'],'image':state['Image'],'files':{},'existing_tasks_modified':False}
 if state['State']['Running']:print(json.dumps(result));raise SystemExit(0)
 for path in list(root.glob('*.json'))+[root/'entry.py']+list((root/'output').glob('*.json')):
  assert path.is_file() and not path.is_symlink() and path.stat().st_size<2*1024**2
  raw=path.read_bytes();result['files'][str(path.relative_to(root))]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'base64':base64.b64encode(raw).decode()}
 logs=subprocess.run(['docker','logs',root.name],capture_output=True)
 for name,data in [('stdout.log',logs.stdout),('stderr.log',logs.stderr)]:result['files'][name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'base64':base64.b64encode(data).decode()}
 print(json.dumps(result));raise SystemExit(0)
a=p['authorization'];assert a['approved'] and a['direct_human_reply_received']
assert a['scope']=='original1337_event12_component34_snapshot_diagnostic_once' and a['stage_manifest_SHA']==p['manifest_SHA']
assert a['execution_count']==a['stage_count']==1 and a['preserve_current_tasks'] and a['no_full_sequence_replay']
assert resource['disk_free_bytes']>1024**3 and resource['MemAvailable']>1024**3
assert set(active)<={'rbf-teacher1337-seq0060-original-numeric-20261028'}
oldstate=json.loads(subprocess.check_output(['docker','inspect',old.name+'-numeric'],text=True))[0]
assert oldstate['Id']=='1e8dd6721e8f7ab3025b58e2330f9d3d3c287d6d339c812987e559a2c2fbfa66' and oldstate['State']['Status']=='exited' and oldstate['State']['ExitCode']==139
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
assert db.stat().st_size==1246150656 and not any(Path(str(db)+s).exists() for s in ['-wal','-shm','-journal'])
if mode=='stage':
 assert not root.exists();root.mkdir();(root/'output').mkdir();save(root/'resource-admission.json',resource)
 for name,spec in p['files'].items():
  assert name in ('entry.py','contract.json') and hashlib.sha256(spec['text'].encode()).hexdigest()==spec['sha256']
  with (root/name).open('x') as f:f.write(spec['text'])
  assert sha(root/name)==spec['sha256']
 save(root/'stage-complete.json',{'status':'completed','manifest_SHA':p['manifest_SHA'],'files':2,'all_SHA_read_back':True,'numeric_started':False});print(json.dumps({'stage':'completed','numeric_started':False}));raise SystemExit(0)
assert mode=='run'
stage=json.loads((root/'stage-complete.json').read_bytes());assert stage['all_SHA_read_back'] and stage['manifest_SHA']==p['manifest_SHA']
for name,spec in p['files'].items():assert sha(root/name)==spec['sha256']
contract=json.loads((root/'contract.json').read_bytes());assert sha(db)==contract['compact_SHA']
for name,spec in contract['frozen_sources']['files'].items():assert sha(namespace/name)==spec['sha256']
assert sha(old/'runtime/compact_teacher_reader.py')==contract['reader_SHA']
save(root/'launch-request.json',{'at':time.time(),'manifest_SHA':p['manifest_SHA'],'authorization_SHA':p['authorization_SHA'],'automatic_retry':False})
cmd=['docker','run','--detach','--name',root.name,'--restart=no','--pull=never','--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--workdir=/output']
for src,dst,ro in [(namespace,'/Volumes/Data/test/recover-before-fuse',True),(db,'/data/state.sqlite',True),(old/'runtime','/reader',True),(root,'/job',True),(root/'output','/output',False)]:cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',image,'-B','-u','/job/entry.py','--contract-sha',p['files']['contract.json']['sha256']]
r=subprocess.run(cmd,capture_output=True,text=True);record={'at':time.time(),'launch_exit_code':r.returncode,'container_ID':r.stdout.strip(),'stderr':r.stderr,'resource_admission':resource,'no_CPU_RAM_threads_or_wall_caps':True,'existing_tasks_modified':False,'full_sequence_replay':False,'automatic_retry':False};save(root/'launch-observation.json',record);assert r.returncode==0,r.stderr;print(json.dumps(record))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['resources','stage','run','collect']);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--authorization',type=Path);ap.add_argument('--authorization-sha256');a=ap.parse_args()
 assert a.output.is_absolute() and a.output.is_relative_to(BASE) and not a.output.exists() and not any(x.is_symlink() for x in (a.output,*a.output.parents))
 manifest=HERE/'stage-manifest.json';m=json.loads(manifest.read_bytes());payload={'mode':a.mode,'manifest_SHA':sha(manifest),'files':{}}
 for spec in m['files']:
  f=HERE/spec['name'];assert f.stat().st_size==spec['bytes'] and sha(f)==spec['sha256'];payload['files'][spec['name']]={'text':f.read_text(),'sha256':spec['sha256']}
 if a.mode in ('stage','run'):
  assert a.authorization and a.authorization_sha256 and sha(a.authorization)==a.authorization_sha256
  auth=json.loads(a.authorization.read_bytes());assert auth['approved'] and auth['direct_human_reply_received'] and auth['stage_manifest_SHA']==sha(manifest)
  assert auth['scope']=='original1337_event12_component34_snapshot_diagnostic_once' and auth['execution_count']==auth['stage_count']==1
  payload.update(authorization=auth,authorization_SHA=a.authorization_sha256)
  with (HERE/(a.mode+'-once-request.json')).open('x') as f:json.dump({'at':datetime.datetime.now().astimezone().isoformat(),'authorization_SHA':a.authorization_sha256,'automatic_retry':False},f,indent=2)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
 with a.output.open('x') as f:json.dump({'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr},f,indent=2)
 assert r.returncode==0,r.stderr
 data=json.loads(r.stdout)
 if a.mode!='collect' or data['state']['Running']:print(json.dumps(data));return
 out=a.output.parent/(a.output.stem+'-readback');out.mkdir(exist_ok=False);pins={}
 for name,spec in data['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  raw=base64.b64decode(spec['base64'],validate=True);assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
  path=out/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw);assert sha(path)==spec['sha256'];pins[name]={k:spec[k] for k in ['bytes','sha256']}
 (out/'all-output-SHA-readback.json').write_text(json.dumps(pins,indent=2)+'\n')
 assert data['state']['Status']=='exited' and data['state']['ExitCode']==0,'Failure preserved; no retry'
 assert sha(out/'contract.json')==sha(HERE/'contract.json') and sha(out/'entry.py')==sha(HERE/'entry.py')
 terminal=json.loads((out/'output/terminal.json').read_bytes());assert terminal['status']=='completed' and terminal['diagnostic_only'] and terminal['full_sequence_repaired'] is False
 contract=json.loads((HERE/'contract.json').read_bytes());assert len(terminal['reports'])==2
 for row,w in zip(terminal['reports'],contract['witnesses']):assert row['witness']==w['name'] and row['raw_SHA']==w['sha256'] and row['original_frozen_function_SHA']==contract['snapshot_function_SHA'] and row['snapshot_returned']
 print(json.dumps({'diagnostic_returned':True,'all_small_output_SHA_read_back':True,'output':str(out),'full_sequence_repaired':False,'scientific_acceptance':False,'no_automatic_retry':True}))
if __name__=='__main__':main()
