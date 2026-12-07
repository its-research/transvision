
import sys,json,pathlib,subprocess,datetime,resource
p=json.load(sys.stdin);root=pathlib.Path(p['root']);c=p['resource_contract']
resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**3,8*1024**3))
cmd=['timeout','--signal=TERM','--kill-after=10',str(c['wall_seconds']+10),'docker','run','--interactive',
 '--name',root.name,'--user',p['user'],'--cpuset-cpus','0','--cpus','1','--memory','2g','--memory-swap','2g',
 '--pids-limit','64','--network','host','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--tmpfs','/tmp:rw,nosuid,nodev,size=16m','--env','CUDA_VISIBLE_DEVICES=',
 '--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--volume',p['code_root']+':/code:ro',
 '--volume',str(root)+':/job:ro','--volume',str(root/'output')+':/output:rw',
 '--entrypoint','python3',c['image'],'/job/job.py']
with (root/'progress.log').open('x') as log:
 run=subprocess.run(cmd,input=json.dumps(p['request']),text=True,stdout=log,stderr=subprocess.STDOUT)
result={'returncode':run.returncode,'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scientific_acceptance':False}
with (root/'supervisor-terminal.json').open('x') as f:json.dump(result,f)
