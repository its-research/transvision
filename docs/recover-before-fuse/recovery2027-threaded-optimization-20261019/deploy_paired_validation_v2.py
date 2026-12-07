import pathlib,json,base64,hashlib,subprocess,shlex
p=pathlib.Path(__file__).resolve().parent/'paired-linux-package-v2'
pins=json.loads((p/'source-pins.json').read_text());names=list(pins)+['source-pins.json']
files={n:base64.b64encode((p/n).read_bytes()).decode() for n in names}
remote='''import pathlib,json,base64,hashlib,subprocess,os
p=json.load(__import__('sys').stdin);r=pathlib.Path('/home/lbin/rbf-recovery2027-paired-replay-v2-20261019')
assert not r.exists(),'existing attempt: inspect, never duplicate'
assert not subprocess.check_output(['docker','ps','-q'],text=True).strip()
assert not pathlib.Path('/home/lbin/rbf-shared-forest-teacher-storage-slot/active.json').exists()
r.mkdir();(r/'output').mkdir()
for n,b in p['files'].items():
 rel=pathlib.Path(n);assert not rel.is_absolute() and '..' not in rel.parts
 f=r/rel;f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(base64.b64decode(b,validate=True))
pins=json.loads((r/'source-pins.json').read_text())
for n,h in pins.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
(r/'request.json').write_text('{}\\n')
with (r/'request.json').open('rb') as inp,(r/'harness.log').open('xb') as out:
 child=subprocess.Popen(['python3','-u',str(r/'harness.py')],stdin=inp,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
h={'host':'lbin@10.100.35.112','root':str(r),'container':r.name,'supervisor_pid':child.pid,'status':'launched supervisor; container admission not yet confirmed'}
(r/'launch.json').write_text(json.dumps(h,indent=2));print(json.dumps(h))
'''
x=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps({'files':files}),capture_output=True,text=True,timeout=60)
record={'returncode':x.returncode,'stdout':x.stdout,'stderr':x.stderr}
(p.parent/'paired-v2-launch-readback.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
