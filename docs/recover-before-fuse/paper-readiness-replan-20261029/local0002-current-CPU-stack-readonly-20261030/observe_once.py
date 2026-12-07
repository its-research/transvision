"""One PID/source-bound CPU delta, progress-tail and native stack; never controls it."""
from pathlib import Path
import datetime,hashlib,json,subprocess,time
P=Path(__file__).resolve().parent
B=P.parent/'teacher3407-remaining19-first-attempts-20261029/sequence0002'
PID=96078

def sha(b):return hashlib.sha256(b).hexdigest()
def command():
    r=subprocess.run(['ps','-p',str(PID),'-o','command='],capture_output=True,text=True)
    assert r.returncode==0 and 'run_remaining_five_scope_sequence_once.py' in r.stdout and '--sequence 0002' in r.stdout,'Exact existing PID unavailable; never restart'
    return sha(r.stdout.encode())
def snap():
    s=subprocess.run(['ps','-p',str(PID),'-o','pid=,etime=,time=,state=,lstart='],capture_output=True,text=True,check=True).stdout.strip()
    cpu=subprocess.run(['ps','-p',str(PID),'-o','time='],capture_output=True,text=True,check=True).stdout.strip()
    # macOS reports accumulated process time as mm:ss or hh:mm:ss.
    parts=cpu.split(':');value=sum(float(x)*60**i for i,x in enumerate(reversed(parts)))
    return dict(snapshot=s,CPU_seconds=value)
def tail():
    lines=(B/'progress.jsonl').read_text().splitlines()
    return json.loads(lines[-1]) if lines else None

def main():
    begin=datetime.datetime.now().astimezone();out=P/begin.strftime('%Y%m%dT%H%M%S');out.mkdir()
    expected=json.loads((B/'attempt-start.json').read_bytes());assert expected['pid']==PID and expected['sequence_id']=='0002'
    assert sha(Path(expected['entry']['path']).read_bytes())==expected['entry']['sha256']
    cmd=command();before=snap();progress_before=tail();wall=time.monotonic()
    raw=out/'native-sample.txt';sampler=subprocess.Popen(['/usr/bin/sample',str(PID),'1','10','-file',str(raw)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    time.sleep(5)
    after=snap();elapsed=time.monotonic()-wall;assert command()==cmd
    sout,serr=sampler.communicate(timeout=30);progress_after=tail()
    result=dict(started=begin.isoformat(),ended=datetime.datetime.now().astimezone().isoformat(),PID=PID,source_entry=expected['entry'],command_sha256=cmd,before=before,after=after,CPU_delta_seconds=after['CPU_seconds']-before['CPU_seconds'],sample_wall_seconds=elapsed,equivalent_process_cores=(after['CPU_seconds']-before['CPU_seconds'])/elapsed,progress_before=progress_before,progress_after=progress_after,actual_sampler_exit_code=sampler.returncode,sampler_stderr=serr,raw_sample=dict(path=str(raw),bytes=raw.stat().st_size,sha256=sha(raw.read_bytes())) if raw.exists() else None,signals_to_target=0,source_or_limits_or_GPU_visibility_changed=False,experiment_calls=0,whole_sequence_accepted=False)
    (out/'read-only-receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(receipt=str(out/'read-only-receipt.json'),CPU_delta_seconds=result['CPU_delta_seconds'],sample_wall_seconds=elapsed,equivalent_process_cores=result['equivalent_process_cores'],latest_progress=progress_after,sampler_exit=sampler.returncode)))
if __name__=='__main__':main()
