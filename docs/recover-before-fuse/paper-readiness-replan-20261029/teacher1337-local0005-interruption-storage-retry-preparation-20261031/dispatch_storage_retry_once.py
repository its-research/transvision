"""One specifically authorized local0005 storage retry; no numerical or remote work."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,re,shutil,subprocess
HERE=Path(__file__).resolve().parent
PREP_SHA='c07870b198e28625087f9f555503c6caedfc49ea63b4e4021128e87923f1c0a0'
MANIFEST_SHA='dfffcd653a10fbccb9988b4926c9555946742dcfb37190d2d82d5fac0a209939'
ENTRY_SHA='c6858e768bfdb86a81f3b3f13928280e5baa6b694547d4eb8df695befd457a71'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):p=Path(p);return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p))
def save(p,x):
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')
def validate_authority(a,entry_SHA):
 assert a['approved'] is True and a['direct_human_reply_received'] is True
 assert a['scope']=='teacher1337_sequence0005_local_storage_interruption_retry_once'
 assert a['execution_count']==1 and a['dispatcher_SHA']==entry_SHA
 assert a['preparation_SHA']==PREP_SHA and a['manifest_SHA']==MANIFEST_SHA and a['source_entry_SHA']==ENTRY_SHA
 assert a['sequence']=='0005' and a['seed']==1337
 assert a['local_lossless_storage_only'] is True and a['no_numerical_model_or_cross_host_execution'] is True
 assert a['preserve_original7_and_interrupted_database_and_journal'] is True
 assert a['no_new_CPU_RAM_thread_affinity_or_GPU_limits'] is True
 assert a['automatic_retry'] is False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);args=ap.parse_args()
 assert sha(args.authorization)==args.authorization_sha256
 a=json.loads(args.authorization.read_bytes());validate_authority(a,sha(Path(__file__)))
 assert sha(HERE/'preparation.json')==PREP_SHA and sha(HERE/'current-storage-series-source-aware-manifest.json')==MANIFEST_SHA
 assert sha(HERE/'run_storage_once.py')==ENTRY_SHA
 assert not any(p.is_symlink() for p in (HERE,*HERE.parents)) and not (HERE/'attempt-once').exists()
 assert not (HERE/'launch.json').exists() and not (HERE/'once-request.json').exists()
 prep=json.loads((HERE/'preparation.json').read_bytes());assert prep['entry_sha256']==ENTRY_SHA and prep['sequence']=='0005' and prep['seed']==1337
 for p in prep['source_pins']:assert ref(p['path'])==p
 prior=Path(prep['old_interrupted_attempt_preserved']);assert prior.is_dir()
 assert not (prior/'actual-exit.json').exists() and not (prior/'source-bound-lossless-storage-complete.json').exists()
 original_start=json.loads((prior/'actual-start.json').read_bytes())
 boot=subprocess.check_output(['sysctl','kern.boottime'],text=True)
 boot_epoch=int(re.search(r'sec = (\d+)',boot).group(1));assert boot_epoch>datetime.datetime.fromisoformat(original_start['at']).timestamp()
 pid=original_start['PID'];assert pid==73991
 ps=subprocess.run(['ps','-p',str(pid),'-o','pid=,comm='],capture_output=True,text=True)
 assert ps.returncode==1 and not ps.stdout.strip(),'Old process not authoritatively absent; preserve and inspect'
 for item in prep['original_files']:
  f=Path(item['path']);assert f.is_file() and f.stat().st_size==item['bytes']
  assert not any(p.is_symlink() for p in (f,*f.parents))
 raw=Path(prep['database']['path']);assert not any(Path(str(raw)+s).exists() for s in ('-wal','-journal','-shm'))
 assert shutil.disk_usage(HERE).free>2*prep['max_storage_output_bytes']+prep['free_storage_reserve_bytes']
 memory=subprocess.run(['/usr/bin/memory_pressure','-Q'],capture_output=True,text=True);assert memory.returncode==0
 resources=dict(at=datetime.datetime.now().astimezone().isoformat(),memory_observed=memory.stdout,free_bytes=shutil.disk_usage(HERE).free,no_new_CPU_RAM_thread_affinity_GPU_caps=True)
 save(HERE/'resource-prelaunch.json',resources)
 save(HERE/'once-request.json',dict(at=resources['at'],authorization=ref(args.authorization),dispatcher=ref(Path(__file__)),automatic_retry=False))
 with (HERE/'supervisor.stdout.log').open('x') as out,(HERE/'supervisor.stderr.log').open('x') as err:
  child=subprocess.Popen([prep['python'],'-B','-u',str(HERE/'run_storage_once.py')],stdout=out,stderr=err,start_new_session=True,env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1'})
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),PID=child.pid,sequence='0005',seed=1337,entry_sha256=ENTRY_SHA,dispatcher_SHA=sha(Path(__file__)),authorization=ref(args.authorization),scope='local_lossless_storage_only',numeric_execution=False,cross_host_transfer=False,automatic_retry=False,previous_attempt_preserved=str(prior))
 save(HERE/'launch.json',result);print(json.dumps(result))
if __name__=='__main__':main()
