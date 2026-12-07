"""Read-only SSH112 pilot collection; no launch, numerical recompute, or full46 claim."""
from pathlib import Path
import argparse,ast,copy,datetime,hashlib,importlib.util,json,shlex,subprocess,sys
P=Path(__file__).resolve().parent
REMOTE='/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028'
CONTAINER='rbf-teacher-numeric0087-reference-complete-20261028'
ENTRY_SHA='1bab5c1492a3d52b917f371769cc3cacd2a2da0b9ce2a5d0898138d4232748f3'
PLAN_SHA='8a5b1437175dc17ce7d57d54ddc08d8449e3f045013f371a7be816c2cf7c9cbd'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def ssh(code):
 return subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],timeout=60)
def validator():
 plan=json.loads((P/'pilot0087-prepared/pilot-plan.json').read_bytes());assert sha(P/'pilot0087-prepared/pilot-plan.json')==PLAN_SHA
 assert sha(P/'pilot0087_entry.py')==ENTRY_SHA
 for name,pin in plan['entry_files'].items():assert sha(P/'entry'/name)==pin['sha256']
 sys.path.insert(0,str(P/'entry'));spec=importlib.util.spec_from_file_location('pilot_actual_full46_join',P/'entry/join_mixed_teacher_numeric.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 data=mod.read_manifest(P/'entry/candidate-input-manifest.json',plan['manifest_sha256'])
 original=next(n for n in ast.parse((P/'entry/join_mixed_teacher_numeric.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='join')
 match=lambda n:isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='r' and isinstance(n.iter,ast.Name) and n.iter.id=='reports'
 loop=next(n for n in original.body if match(n));partial=copy.deepcopy(original);partial.name='check_one_complete_sequence_only';end=next(i for i,n in enumerate(partial.body) if match(n));partial.body=partial.body[:end+1]
 partial.body[0]=ast.parse('assert len(data["rows"])==46 and len(reports)==1 and reports[0]["sequence_id"]=="0087"').body[0]
 partial.body+=ast.parse('return {"checked_sequences":sorted(seen),"labels":labels,"producer_counts":source_counts,"full46_accepted":False,"priority_training_admitted":False}').body
 assert ast.dump(loop,include_attributes=False)==ast.dump(next(n for n in partial.body if match(n)),include_attributes=False)
 count=sum(isinstance(n,ast.Assert) for n in ast.walk(loop));assert count==30
 ns=dict(vars(mod));exec(compile(ast.fix_missing_locations(ast.Module(body=[partial],type_ignores=[])),'<unchanged-full46-per-report-loop>','exec'),ns)
 proof={'joiner_sha256':sha(P/'entry/join_mixed_teacher_numeric.py'),'manifest_sha256':plan['manifest_sha256'],'unchanged_per_report_assertions':count,'per_report_loop_AST_sha256':hashlib.sha256(ast.dump(loop,include_attributes=False).encode()).hexdigest(),'original_full46_join_unchanged':True,'numeric_execution':False,'full46_accepted':False}
 return plan,data,ns['check_one_complete_sequence_only'],proof

def main():
 a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);a.add_argument('--preflight-only',action='store_true');args=a.parse_args();assert not sys.flags.optimize
 out=args.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(x.is_symlink() for x in (out,*out.parents));out.mkdir(exist_ok=False)
 plan,data,check,proof=validator();save(out/'validator-source-proof.json',proof)
 if args.preflight_only:print(json.dumps(proof));return
 # Read only the named persistent container. Missing/unknown is not restart authority.
 status=json.loads(ssh('import json,subprocess;print(subprocess.check_output(["docker","inspect","'+CONTAINER+'"],text=True))'))[0]
 assert status['Name']=='/'+CONTAINER and status['Image']==plan['image_ID']
 host=status['HostConfig'];assert all(host.get(k,0)==0 for k in ('CpuQuota','CpuPeriod','NanoCpus','Memory','MemorySwap','CpuShares')) and not host.get('CpusetCpus')
 assert status['Config']['Cmd']==['python','/numeric/pilot0087_entry.py'] and status['Config']['User']=='1000:1000' and host['NetworkMode']=='none'
 state=status['State'];save(out/'container-state.json',{'Id':status['Id'],'Image':status['Image'],'Name':status['Name'],'State':state,'actual_no_added_CPU_or_memory_caps':True,'observed_CPU_affinity_not_modified':True})
 if state['Running']:
  logs=ssh('import subprocess;print(subprocess.check_output(["docker","logs","--tail","8","'+CONTAINER+'"],stderr=subprocess.STDOUT,text=True))');(out/'progress.log').write_bytes(logs)
  print(json.dumps({'running':True,'terminal_acceptance':False,'full46_accepted':False}));return
 assert state['Status'] in ('exited','dead'),'Unknown Docker state; preserve and inspect, never restart'
 logcode='import subprocess,hashlib,json;raw=subprocess.check_output(["docker","logs","'+CONTAINER+'"],stderr=subprocess.STDOUT);print(json.dumps({"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}))'
 logpin=json.loads(ssh(logcode));dest=out/'container-complete.log'
 with dest.open('xb') as f:subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112',shlex.join(['docker','logs',CONTAINER])+' 2>&1'],stdout=f,check=True,timeout=120)
 assert dest.stat().st_size==logpin['bytes'] and sha(dest)==logpin['sha256'] and json.loads(ssh(logcode))==logpin
 save(out/'container-log-SHA-readback.json',logpin)
 allowed=['human-authorization.json','execution-started.json','resource-admission.json','command-and-sources.json','numeric.log','result-summary.json','terminal.json','failure.json','output/execution.json','output/independent-targets.json']
 script='import pathlib,hashlib,json\nr=pathlib.Path('+repr(REMOTE)+')\nnames='+repr(allowed)+'\nrows=[]\nfor n in names:\n p=r/n\n if p.is_file() and not p.is_symlink():rows.append({"path":n,"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()})\nprint(json.dumps(rows))'
 inventory=json.loads(ssh(script));save(out/'remote-output-inventory.json',inventory);downloads={}
 for row in inventory:
  n=row['path'];assert n in allowed;dest=out/'readback'/n;dest.parent.mkdir(parents=True,exist_ok=True)
  remote=REMOTE+'/'+n
  with dest.open('xb') as f:subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','cat '+shlex.quote(remote)],stdout=f,check=True,timeout=120)
  assert dest.stat().st_size==row['bytes'] and sha(dest)==row['sha256'];downloads[n]=row
 # Recheck remote output hashes after transfer; never substitute report registration for full readback.
 assert json.loads(ssh(script))==inventory;save(out/'all-output-SHA-readback.json',{'files':downloads,'all_remote_local_SHA_equal':True,'source_or_failure_data_deleted':False})
 assert state['ExitCode']==0 and not state['OOMKilled'],'Failed terminal output retained; no automatic retry'
 required=set(allowed)-{'failure.json'};assert required<=set(downloads)
 load=lambda n:json.loads((out/'readback'/n).read_bytes())
 auth=load('human-authorization.json');assert auth['approved'] is True and auth['scope']=='teacher3407_complete_sequence0087_independent_numeric_once' and auth['execution_count']==1 and auth['entry_sha256']==ENTRY_SHA and auth['plan_sha256']==PLAN_SHA and auth['direct_human_reply']
 started=load('execution-started.json');assert started['authorization_sha256']==downloads['human-authorization.json']['sha256'] and started['entry_sha256']==ENTRY_SHA and started['execution_count_consumed'] is True
 terminal=load('terminal.json');execution=load('output/execution.json');assert terminal['numeric_exit_code']==0 and terminal['failure'] is None and execution['failure'] is None and execution['sequence']=='0087' and execution['source_task']==plan['source_task']
 admission=load('resource-admission.json');assert admission['resource_admission_passed'] is True and admission['input_manifest_sha256']==plan['manifest_sha256'] and admission['resource_policy']=='inherit_host_no_added_caps' and admission['host_route']=='SSH112'
 sources=load('command-and-sources.json');assert sources['entry_sha256']==ENTRY_SHA and sources['plan_sha256']==PLAN_SHA and sources['driver_sha256']==plan['entry_files']['run_mixed_teacher_numeric.py']['sha256']
 report=load('output/independent-targets.json');checked=check([report],data,plan['manifest_sha256']);assert checked['checked_sequences']==['0087'] and checked['labels']==17307 and report['events']==20
 summary=load('result-summary.json');assert summary['report_sha256']==downloads['output/independent-targets.json']['sha256'] and summary['complete_sequence_numeric_checks_passed'] is True
 result={'at':datetime.datetime.now().astimezone().isoformat(),'sequence':'0087','events':20,'labels':17307,'factor_rows':report['original_factors']['rows'],'all_output_bytes_SHA_read_back':True,'all_original_per_report_checks':checked,'source_proof':proof,'container_exit_code':0,'full46_accepted':False,'priority_training_admitted':False,'formal_resource_benchmark':False,'teacher_or_A100_changed':False}
 save(out/'complete-pilot0087-readback.json',result);print(json.dumps(result))
if __name__=='__main__':main()
