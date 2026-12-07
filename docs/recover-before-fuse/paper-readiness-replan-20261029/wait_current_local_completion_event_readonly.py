"""Read-only one-shot process-exit event wait, never a scheduler or experiment."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,select,subprocess,contextlib
HERE=Path(__file__).resolve().parent

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--watch',choices=['local0002','rank2_source'],required=True);a=parser.parse_args()
 if a.watch=='local0002':
  source=HERE/'teacher3407-remaining19-first-attempts-20261029/sequence0002/attempt-start.json';start=json.loads(source.read_bytes());pid=start['pid'];required=['run_remaining_five_scope_sequence_once.py','--sequence 0002']
 else:
  source=HERE/'rank7-qualified-source-handoff-20261030/first-rank2-execution/actual-child-start.json';start=json.loads(source.read_bytes());assert start['entry_sha256']=='7019c4f9bd9ddb6a7bb0d1b14762777d1005f8e8dbacfc44f5fe3dc8e9c591fc';pid=start['PID'];required=['read_batch_once.py','--rank 2']
 command=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True);assert command.returncode==0 and all(v in command.stdout for v in required),'Inspect original attempt; no restart inferred'
 before=subprocess.check_output(['ps','-p',str(pid),'-o','pid=,etime=,time=,state=,lstart='],text=True).strip()
 path=HERE/(a.watch+'-existing-process-exit-wait.jsonl')
 with path.open('x') as stream,contextlib.closing(select.kqueue()) as queue:
  def emit(row):stream.write(json.dumps(row)+'\n');stream.flush();print(json.dumps(row),flush=True)
  event=select.kevent(pid,filter=select.KQ_FILTER_PROC,flags=select.KQ_EV_ADD|select.KQ_EV_ONESHOT,fflags=select.KQ_NOTE_EXIT)
  queue.control([event],0,0)
  emit(dict(phase='one_existing_process_exit_wait_begin',at=datetime.datetime.now().astimezone().isoformat(),watch=a.watch,observer_PID=os.getpid(),target_PID=pid,target_command_SHA=hashlib.sha256(command.stdout.encode()).hexdigest(),verified_process_metadata=before,source_start_record=str(source),signals_sent=False,periodic_or_timed_job=False,task_changes=0))
  events=queue.control(None,1,None);assert len(events)==1 and events[0].ident==pid and events[0].fflags & select.KQ_NOTE_EXIT
  emit(dict(phase='one_existing_process_exit_event',at=datetime.datetime.now().astimezone().isoformat(),watch=a.watch,target_PID=pid,does_not_prove_numerical_or_source_SHA_acceptance=True,original_collector_still_required=True,task_changes=0))
if __name__=='__main__':main()
