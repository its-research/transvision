"""Collect this terminal pair only; SHA/AST/report checks execute on112."""
from pathlib import Path
import argparse,json,subprocess,shlex,base64,datetime
D=Path(__file__).absolute().parent;P=D.parent
remote=r'''
from pathlib import Path
import json,sys,subprocess,hashlib,base64,ast,datetime
p=json.load(sys.stdin);launch=p['launch'];cid=launch['container_ID'];root=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102')
assert json.loads((root/'numeric-pair-launch.json').read_bytes())==launch
x=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
assert x['Id']==cid and x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb' and x['State']['StartedAt']==launch['actual_started_UTC'] and x.get('RestartCount',0)==0
if x['State']['Running']:
 logs=subprocess.check_output(['docker','logs','--tail','4',cid],text=True,stderr=subprocess.STDOUT);print(json.dumps({'pending':True,'attempt_consumed':False,'actual_state':x['State'],'latest_logs':logs}));raise SystemExit(0)
assert x['State']['Status']=='exited' and x['State']['FinishedAt']!='0001-01-01T00:00:00Z'
sha=lambda raw:hashlib.sha256(raw).hexdigest();prep=json.loads((root/'loader-fixed-preparation.json').read_bytes());folder=Path(prep['namespace'])/Path(prep['logical_folder']).relative_to('/Volumes/Data/test/recover-before-fuse')
entry=(folder/'compare_once.py').read_bytes();reader=(folder/'independent_readback.py').read_bytes();assert sha(entry)==prep['entry_SHA256'] and sha(reader)==prep['reader_SHA256']
assert sha(p['original_reader'].encode())=='8b3a62c4dfc219d97a8d35c259d7aff43a4c29bb28da93c6a8f9d1df82efdc4e'
restored=reader.decode().replace(prep['entry_SHA256'],'c4323a55dca5014d636dfefd84d941c4d9755168818eec22a900c20f45e3bc85').replace('teacher3407_full0087_idle_wait_Linux_once','teacher3407_full0087_idle_wait_local_once').replace('approved once Linux full0087 idle-wait paired qualification','approved once local full0087 idle-wait paired qualification').replace("assert not attempt['source_publication'] and attempt['remote_execution']","assert not attempt['source_publication'] and not attempt['remote_execution']")
assert ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(p['original_reader']),include_attributes=False),'Independent reader changed outside explicit platform identity aliases'
files={};large=[]
def capture(name,path):
 assert path.is_file() and not path.is_symlink();before=path.stat();h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 after=path.stat();assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
 row={'bytes':after.st_size,'sha256':h.hexdigest()}
 if row['bytes']>2*1024**2:large.append({'name':name,**row});return
 raw=path.read_bytes();assert len(raw)==row['bytes'] and sha(raw)==row['sha256'];files[name]={**row,'base64':base64.b64encode(raw).decode()}
for file in sorted((root/'work').rglob('*')):
 if file.is_file():capture(str(file.relative_to(root/'work')),file)
for name in ['loader-fixed-preparation.json','parent-authority.json','numeric-pair-once-request.json','numeric-pair-launch.json','source-preflight-loader-fix-result.json']:
 capture('control/'+name,root/name)
for name in ['compare_once.py','independent_readback.py','summary_contract.py','supervise_pair_once.py','direct-human-full0087-idle-wait-once.json']:capture('source/'+name,folder/name)
assert large==[{'name':'once/original0087.sqlite','bytes':104509440,'sha256':'6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9'}]
logs=subprocess.run(['docker','logs',cid],text=False,capture_output=True,check=True)
for name,raw in [('control/docker.stdout.log',logs.stdout),('control/docker.stderr.log',logs.stderr)]:
 assert len(raw)<=2*1024**2;files[name]={'bytes':len(raw),'sha256':sha(raw),'base64':base64.b64encode(raw).decode()}
terminal=json.loads((root/'work/execution/terminal.json').read_bytes());ok=x['State']['ExitCode']==0 and not x['State']['OOMKilled'] and not x['State']['Dead'] and not x['State']['Restarting'] and terminal['status']=='completed' and terminal['numeric_exit_code']==terminal['independent_reader_exit_code']==0
qualified=None
if ok:
 proof=json.loads((root/'work/once/independent-paired-readback.json').read_bytes());assert proof['all_seven_source_members_fully_SHA_verified'] and proof['all_control_artifacts_fully_SHA_verified'] and proof['semantic_ATOL_RTOL']==[1e-8,1e-8]
 for phase in ['numeric','trajectory']:
  q=proof['phases'][phase];assert q['events']==20 and q['labels']==17307 and q['all_label_result_digests_byte_equal'] and q['all_frozen_summary_values_equal_except_elapsed']
 for row in proof['evidence']:
  logical=Path(row['path']);rel=logical.relative_to(Path(prep['output']));saved=files['once/'+str(rel)];assert saved['bytes']==row['bytes'] and saved['sha256']==row['sha256']
 qualified={'phases':proof['phases'],'baseline_total_wall_seconds':proof['two_phase_baseline_wall_seconds'],'candidate_total_wall_seconds':proof['two_phase_candidate_wall_seconds'],'observed_reduction':proof['observed_two_phase_wall_reduction_fraction'],'source_bound_0087_pair_only_qualified':True,'full_cohort_or_formal_same_resource_three_repeats':False}
final=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0];assert final['State']==x['State'] and final.get('RestartCount',0)==0
print(json.dumps({'pending':False,'actual_state':x['State'],'terminal':terminal,'all_reader_assertions_unchanged_except_explicit_platform_aliases':True,'files':files,'large_original_database_reference_only':large,'qualified_pair':qualified,'scientific_cohort_qualified_sequences_added':0,'automatic_retry':False}))
'''
verify=r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin)
for name,row in p.items():
 b=base64.b64decode(row['base64'],validate=True);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
print(json.dumps({'all_Mac_saved_bytes_streamed_back_and_SHA_verified_on112':True,'files':len(p),'bytes':sum(r['bytes'] for r in p.values()),'Mac_SHA_or_numerical_work':False}))
'''
def call(code,payload):
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True,timeout=90)
 assert r.returncode==0,r.stderr
 return json.loads(r.stdout)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.absolute();assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not out.exists()
 launch=json.loads((D/'idle0087-Linux-full-pair-launch-20261102.json').read_text());x=call(remote,{'launch':launch,'original_reader':(P/'teacher-idle-wait-full0087-control-20261030/independent_readback.py').read_text()})
 if x['pending']:print(json.dumps(x));return
 out.mkdir();(out/'remote-terminal-inventory.json').write_text(json.dumps(x)+'\n')
 saved={}
 for name,row in x['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts;dest=out/'readback'/rel;assert not any(q.is_symlink() for q in (dest,*dest.parents));dest.parent.mkdir(parents=True,exist_ok=True)
  raw=base64.b64decode(row['base64'],validate=True);assert len(raw)==row['bytes']
  with dest.open('xb') as f:f.write(raw)
  saved[name]={'bytes':row['bytes'],'sha256':row['sha256'],'base64':base64.b64encode(dest.read_bytes()).decode()}
 seal=call(verify,saved);(out/'all-saved-bytes-SHA-on112.json').write_text(json.dumps(seal,indent=2)+'\n');report={'at':datetime.datetime.now().astimezone().isoformat(),'CID':launch['container_ID'],'actual_started_UTC':launch['actual_started_UTC'],'actual_state':x['actual_state'],'terminal':x['terminal'],'saved_SHA_proof':seal,'qualified_pair':x['qualified_pair'],'source_bound_reader_AST_retained':x['all_reader_assertions_unchanged_except_explicit_platform_aliases'],'new_scientifically_qualified_sequences':0,'full_A_K_complete':False,'automatic_retry':False};(out/'complete-pair-readback.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
