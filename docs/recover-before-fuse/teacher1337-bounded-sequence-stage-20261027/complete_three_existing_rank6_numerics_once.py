"""Collect and postcheck exactly three already-running attempts once, then exit.

No new numerical attempt, retry, restart, task mutation or scheduled automation.
"""
from pathlib import Path
import datetime,hashlib,json,os,shlex,subprocess,sys,time
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
OUT=B/'teacher1337-existing-three-numerics-completion-20261028T0405'
CASES={'0032':{'root':'/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253','container':'rbf-teacher1337-seq0032-original-numeric-20261027'},'0047':{'root':'/home/lbin/rbf-teacher1337-sequence0047-original-prepared-20261027T2320','container':'rbf-teacher1337-seq0047-original-numeric-20261027'},'0060':{'root':'/home/lbin/rbf-teacher1337-sequence0060-original-prepared-20261028T0025','container':'rbf-teacher1337-seq0060-original-numeric-20261028'}}
QUERY=r'''
from pathlib import Path
import json,subprocess,sys,time
p=json.load(sys.stdin);out={}
for sid,row in p.items():
 assert sid in ('0032','0047','0060');root=Path(row['root'])
 try:
  state=json.loads(subprocess.check_output(['docker','inspect',row['container']],text=True,stderr=subprocess.DEVNULL))[0]['State'];term=root/'numeric-supervisor-terminal.json';out[sid]={'at':time.time(),'container_state':state,'terminal':json.loads(term.read_text()) if term.exists() else None,'process_modified':False}
 except Exception as e:out[sid]={'at':time.time(),'observation_unavailable':True,'exception_type':type(e).__name__,'process_not_restarted':True}
print(json.dumps(out))
'''
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
def main():
 assert not OUT.exists();post=P/'postcheck_original_rank6_completed.py';checks=json.loads((P/'rank6-generic-postcheck-field-checks-20261028.json').read_bytes());assert checks['checks_passed']==8 and checks['entry_SHA']==sha(post)
 files={post:sha(post)}
 for sid in CASES:
  collector=P/f'sequence{sid}-original-numeric-preparation/collect_sequence{sid}_terminal_once.py';assert collector.is_file();files[collector]=sha(collector)
 def source_pins():
  for f,h in files.items():assert sha(f)==h,'live completion source changed; no stage retry'
 claim=P/'complete-three-existing-rank6-numerics-once.json';save(claim,{'at':now(),'PID':os.getpid(),'entry_SHA':sha(__file__),'output':str(OUT),'existing_cases':CASES,'source_pins':{str(f):h for f,h in files.items()},'new_numeric_execution':False,'scheduled_automation':False,'automatic_retry':False});OUT.mkdir();results={};overall_failure=False
 def run(stage,sid,args):
  source_pins();start=time.monotonic();log=OUT/(sid+'-'+stage+'.log')
  with log.open('x') as f:
   child=subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=f,stderr=subprocess.STDOUT)
   save(OUT/(sid+'-'+stage+'-started.json'),{'at':now(),'PID':child.pid,'argv':list(map(str,args)),'new_numeric_execution':False})
   while True:
    try:code=child.wait(timeout=30);break
    except subprocess.TimeoutExpired:print(json.dumps({'at':now(),'sequence':sid,'stage':stage,'PID':child.pid,'wall_seconds':time.monotonic()-start,'numeric_reexecuted':False}),flush=True)
  save(OUT/(sid+'-'+stage+'-observed-exit.json'),{'at':now(),'observed_exit_code':code,'wall_seconds':time.monotonic()-start,'automatic_retry':False});return code
 while len(results)<len(CASES):
  source_pins();pending={k:v for k,v in CASES.items() if k not in results};r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(QUERY)],input=json.dumps(pending),capture_output=True,text=True)
  if r.returncode:
   print(json.dumps({'at':now(),'phase':'read_only_observation_unavailable','existing_attempts_not_restarted':True}),flush=True);time.sleep(60);continue
  state=json.loads(r.stdout);assert set(state)==set(pending)
  for sid,obs in state.items():
   term=obs.get('terminal');live=obs.get('container_state',{})
   if not term or live.get('Running',True):continue
   save(OUT/(sid+'-actual-numeric-terminal-observed.json'),{'at':now(),**obs})
   collected=OUT/('sequence'+sid);collector=P/f'sequence{sid}-original-numeric-preparation/collect_sequence{sid}_terminal_once.py';cc=run('terminal-collection',sid,[collector,'--output',collected]);row={'at':now(),'sequence':sid,'collected':str(collected),'collector_actual_exit_code':cc,'numeric_actual_exit_code':term['observed_container_exit_code'],'new_numeric_execution':False,'automatic_retry':False,'full46_accepted':False}
   if cc==0 and term['observed_container_exit_code']==0 and live.get('Status')=='exited' and live.get('ExitCode')==0:
    proof=OUT/(sid+'-complete-source-and-original-postconditions.json');pc=run('original-source-postcheck',sid,[post,'--sequence',sid,'--collected',collected,'--output',proof]);row['postcheck_actual_exit_code']=pc
    if pc==0:
     audit=json.loads(proof.read_bytes());assert audit['complete_scoped_six_oracle_source_postcheck_passed'] and not audit['numeric_oracles_reexecuted'];row.update(postcheck=str(proof),postcheck_SHA=sha(proof),complete_scoped_six_oracle_and_source_passed=True)
    else:row['needs_review_outputs_preserved']=True;overall_failure=True
   else:row['needs_review_outputs_preserved']=True;overall_failure=True
   results[sid]=row;tmp=OUT/'current-results.tmp';tmp.write_text(json.dumps(results,indent=2)+'\n');os.replace(tmp,OUT/'current-results.json');print(json.dumps(row),flush=True)
  if len(results)<len(CASES):print(json.dumps({'at':now(),'phase':'waiting_same_existing_numeric_attempts','pending_sequences':sorted(set(CASES)-set(results)),'actual_states':state,'new_numeric_execution':False}),flush=True);time.sleep(60)
 save(OUT/'pipeline-terminal.json',{'at':now(),'results':results,'any_stage_needs_review':overall_failure,'new_numeric_execution':False,'automatic_retry':False,'full46_accepted':False,'full_A_K_complete':False});raise SystemExit(1 if overall_failure else 0)
if __name__=='__main__':main()
