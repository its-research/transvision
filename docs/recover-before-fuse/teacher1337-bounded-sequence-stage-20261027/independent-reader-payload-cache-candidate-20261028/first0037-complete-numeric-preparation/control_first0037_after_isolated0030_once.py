"""Explicitly authorized first0037 stage/preflight/numeric attempt; never retry failures."""
from pathlib import Path
import argparse,datetime,hashlib,json,shlex,subprocess
HERE=Path(__file__).resolve().parent
ROOT='/home/lbin/rbf-original1337-first0037-cache-numeric-20261028'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()

REMOTE=r'''
from pathlib import Path,PurePosixPath
import sys,json,hashlib,shutil,subprocess,os,time
stream=sys.stdin.buffer;p=json.loads(stream.readline());root=Path(p['root']);mode=p['mode']
manifest=json.loads(p['manifest_text']);assert hashlib.sha256(p['manifest_text'].encode()).hexdigest()==p['manifest_SHA']
assert manifest['sequence']=='0037' and len(manifest['files'])==18
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
inputs=Path('/home/lbin/rbf-teacher-seed1337-inputs-bounded-20261015')
namespace=Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')
factor=Path('/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028')
reference=Path('/home/lbin/rbf-teacher-final-model-reference-20261028')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
needed=1168982016+8*1024**3+(manifest['total_bytes'] if mode in ('stage','resources') else 0)
active=subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
admission=dict(at=time.time(),free_bytes=free,required_free_bytes=needed,MemAvailable=mem['MemAvailable'],
 CPU_affinity_observed=sorted(os.sched_getaffinity(0)),active_containers=active,new_resource_caps=False,
 resource_admission_passed=free>needed and mem['MemAvailable']>8*1024**3,
 input_namespace_exists=namespace.is_dir() and inputs.is_dir(),numeric_started=False,existing_tasks_modified=False)
if mode=='resources':print(json.dumps(admission));raise SystemExit(0)
auth=p['authorization'];assert auth['approved'] and auth['direct_human_reply_received']
assert auth['scope'] in ('original1337_first0037_full_independent_numeric_once','original1337_first0037_stage_and_source_preflight_once')
assert auth['stage_manifest_SHA']==p['manifest_SHA']
if mode=='stage':assert auth['stage_count']==1
if mode=='preflight':assert auth['source_preflight_count']==1
if mode=='numeric':
 assert auth['scope']=='original1337_first0037_full_independent_numeric_once' and auth['execution_count']==1
assert auth['preserve_current_tasks'] and auth['semantic_ATOL_RTOL']==[1e-8,1e-8] and auth['factor_ATOL_RTOL']==[1e-4,1e-4]
assert admission['resource_admission_passed'] and admission['input_namespace_exists']
assert set(active)<={'rbf-teacher1337-seq0060-original-numeric-20261028','rbf-original1337-first0030-cache-numeric-20261028-numeric'},'Preserve new live tasks and re-evaluate shared resources'
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
def check_isolated0030(p):
 prior=p['qualified0030'];previous=Path('/home/lbin/rbf-original1337-0030-trajectory-isolation-20261028')
 state=json.loads(subprocess.check_output(['docker','inspect',previous.name+'-numeric'],text=True))[0]['State']
 assert state['Status']=='exited' and not state['Running'] and state['ExitCode']==0
 verification=previous/'output'/'verification'
 terminal=json.loads((verification/'terminal.json').read_bytes())
 assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
 assert terminal['contract_sha256']==prior['contract_SHA']
 assert sha(verification/'sequence-numeric-result.json')==terminal['numeric_result_sha256']==prior['target_report_SHA']
 assert sha(verification/'trajectory-child-result.json')==prior['trajectory_child_report_SHA']
 result=json.loads((verification/'sequence-numeric-result.json').read_bytes())
 factor=json.loads((verification/'original-factors.json').read_bytes())
 assert factor['sequence']=='0030' and factor['factor_report']==prior['original_factor_report']
 assert result['sequence_id']=='0030' and factor['original_database_SHA']==result['original_database_sha256']
 assert factor['factor_report']['rows']==3299 and factor['factor_report']['atol']==factor['factor_report']['rtol']==1e-4
check_isolated0030(p)
if mode=='stage':
 assert not root.exists() and not root.is_symlink();root.mkdir();(root/'output').mkdir()
 save(root/'stage-admission.json',admission)
 with (root/'source-stage-manifest.json').open('x') as f:f.write(p['manifest_text'])
 for spec in manifest['files']:
  name=PurePosixPath(spec['name']);assert name.parts and not name.is_absolute() and '..' not in name.parts and '\\' not in spec['name']
  assert type(spec['bytes']) is int and spec['bytes']>=0
  dest=root/str(name);dest.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();remaining=spec['bytes']
  with dest.open('xb') as f:
   while remaining:
    b=stream.read(min(4*1024**2,remaining));assert b,'Truncated source stage';remaining-=len(b);h.update(b);f.write(b)
  assert h.hexdigest()==spec['sha256'] and sha(dest)==spec['sha256']
 assert not stream.read(1),'Unexpected trailing stage bytes'
 proof=dict(status='completed',stage_manifest_SHA=p['manifest_SHA'],verified_files=18,
  verified_bytes=manifest['total_bytes'],all_source_bytes_SHA_read_back=True,numeric_started=False,automatic_retry=False)
 save(root/'stage-complete.json',proof);print(json.dumps(proof));raise SystemExit(0)
assert mode in ('preflight','numeric')
stage=json.loads((root/'stage-complete.json').read_bytes());assert stage['status']=='completed' and stage['stage_manifest_SHA']==p['manifest_SHA']
for spec in manifest['files']:assert (root/spec['name']).stat().st_size==spec['bytes'] and sha(root/spec['name'])==spec['sha256']
contract=root/'first0037-complete-cache-candidate-contract.json';c=json.loads(contract.read_bytes())
assert c['sequence_id']=='0037' and c['expected_events']==119
assert sha(factor/'runner.py')==c['factor_wrapper_SHA'] and sha(factor/'frozen-factor-collector.py')==c['factor_source_SHA']
for name,pin in c['factor_reference_receipts'].items():assert sha(reference/name)==pin
marker=root/(mode+'-request.json');assert not marker.exists(),'Inspect same attempt; never restart or duplicate'
if mode=='numeric':
 pre=json.loads((root/'preflight-complete.json').read_bytes());assert pre['actual_container_exit_code']==0
 observed=json.loads(pre['stdout'].splitlines()[-1]);assert observed['numeric_oracle_called'] is False
 assert observed['whole_schedule_order_and_SHA_passed'] and observed['original_input_files_current_SHA']==32692
save(marker,dict(at=time.time(),contract_SHA=sha(contract),stage_manifest_SHA=p['manifest_SHA'],automatic_retry=False))
name=root.name+'-'+mode
assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
cmd=['docker','run','--detach','--name',name,'--restart=no','--pull=never','--network=none','--read-only',
 '--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000','--gpus','all','--workdir=/output']
R='/Volumes/Data/test/recover-before-fuse'
for src,dst,ro in [(namespace,R,True),(inputs/'artifacts',R+'/artifacts',True),(inputs/'receipts',R+'/receipts',True),
 (inputs,'/inputs',True),(root/'sample','/sample',True),(root,'/job',True),(root/'runtime','/runtime',True),
 (root/'output','/output',False),(factor,'/factor-source',True),(reference,'/reference',True)]:
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint=/usr/bin/python3.12',image,'-B']
if mode=='preflight':cmd+=['/job/preflight_first0037_complete_cache_candidate.py',sha(contract)]
else:cmd+=['/job/run_first0037_complete_cache_candidate.py','--contract','/job/'+contract.name,'--contract-sha256',sha(contract),'--output','/output/verification']
launch=subprocess.run(cmd,capture_output=True,text=True);record=dict(admission,actual_docker_launch_exit_code=launch.returncode,
 container_name=name,container_ID=launch.stdout.strip(),stderr=launch.stderr,command=cmd,automatic_retry=False)
save(root/(mode+'-launch.json'),record);assert launch.returncode==0,launch.stderr
if mode=='preflight':
 wait=subprocess.run(['docker','wait',name],capture_output=True,text=True);logs=subprocess.run(['docker','logs',name],capture_output=True,text=True)
 record.update(actual_container_exit_code=int(wait.stdout.strip()),actual_docker_wait_exit_code=wait.returncode,stdout=logs.stdout,stderr=logs.stderr)
 save(root/'preflight-complete.json',record)
 assert wait.returncode==0 and record['actual_container_exit_code']==0,logs.stderr
print(json.dumps(record))
'''

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['resources','stage','preflight','numeric'])
 ap.add_argument('--output',type=Path,required=True);ap.add_argument('--authorization',type=Path);ap.add_argument('--authorization-sha256');ap.add_argument('--qualified0030',type=Path);a=ap.parse_args()
 assert a.output.is_absolute() and a.output.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not a.output.exists()
 manifest_path=HERE/'source-stage-manifest.json';manifest=json.loads(manifest_path.read_bytes())
 payload=dict(root=ROOT,mode=a.mode,manifest_text=manifest_path.read_text(),manifest_SHA=sha(manifest_path))
 if a.mode!='resources':
  assert a.authorization and a.authorization_sha256 and sha(a.authorization)==a.authorization_sha256
  auth=json.loads(a.authorization.read_bytes());assert auth['approved'] and auth['direct_human_reply_received']
  assert auth['stage_manifest_SHA']==sha(manifest_path);payload['authorization']=auth
  assert a.qualified0030 and a.qualified0030.is_relative_to('/Volumes/Data/test/recover-before-fuse')
  prior=json.loads(a.qualified0030.read_bytes());assert prior['sequence']=='0030' and prior['seed']==1337
  assert prior['events']==148 and prior['observations']==3299 and prior['factor_rows']==3299
  assert prior['actual_container_exit_code']==prior['actual_SSH_exit_code']==0
  assert prior['original_six_numeric_oracles_passed'] and prior['isolated_full_trajectory_child_verified']
  assert prior['all_small_outputs_and_source_SHA_read_back'] and prior['source_gzip_full_SHA_reread_on112']
  assert prior['registered_original_archive_size_SHA_refreshed'] and prior['all7_original_source_members_current_SHA_reread']
  assert prior['semantic_ATOL_RTOL']==[1e-8,1e-8] and prior['factor_ATOL_RTOL']==[1e-4,1e-4]
  assert prior['original_factor_report']['rows']==3299
  assert prior['original_factor_report']['atol']==prior['original_factor_report']['rtol']==1e-4
  target=Path(prior['target_report']);assert target.is_relative_to('/Volumes/Data/test/recover-before-fuse')
  assert not any(x.is_symlink() for x in (target,*target.parents))
  assert sha(target)==prior['target_report_SHA']
  payload['qualified0030']=prior;payload['qualified0030_SHA']=sha(a.qualified0030)
  if a.mode=='stage':
   for spec in manifest['files']:
    source=Path(spec['source']);assert source.is_file() and not any(x.is_symlink() for x in (source,*source.parents))
    assert source.stat().st_size==spec['bytes'] and sha(source)==spec['sha256']
  marker=HERE/(a.mode+'-local-once-request.json')
  with marker.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),authorization_SHA=a.authorization_sha256,manifest_SHA=sha(manifest_path),automatic_retry=False),f,indent=2)
 wire=json.dumps(payload).encode()+b'\n'
 command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','Compression=no','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)]
 if a.mode=='stage':
  for spec in manifest['files']:
   source=Path(spec['source']);assert source.is_file() and not any(x.is_symlink() for x in (source,*source.parents))
   assert source.stat().st_size==spec['bytes'] and sha(source)==spec['sha256']
  error=a.output.with_suffix('.stderr.log')
  with a.output.with_suffix('.stdout.log').open('xb') as stdout,error.open('xb') as stderr:
   proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr)
   send_error=None
   try:
    proc.stdin.write(wire)
    for spec in manifest['files']:
     with Path(spec['source']).open('rb') as source:
      for block in iter(lambda:source.read(4*1024**2),b''):proc.stdin.write(block)
    proc.stdin.close();code=proc.wait()
   except BaseException as exc:
    send_error=repr(exc)
    try:proc.stdin.close()
    except OSError:pass
    code=proc.wait()
  result=dict(actual_SSH_exit_code=code,stdout=a.output.with_suffix('.stdout.log').read_text(),stderr=error.read_text(),send_error=send_error)
 else:
  result0=subprocess.run(command,input=wire,capture_output=True);result=dict(actual_SSH_exit_code=result0.returncode,stdout=result0.stdout.decode(),stderr=result0.stderr.decode())
 with a.output.open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),mode=a.mode,automatic_retry=False,**result),f,indent=2)
 assert result['actual_SSH_exit_code']==0 and not result.get('send_error'),result['stderr'];print(result['stdout'])

if __name__=='__main__':main()
