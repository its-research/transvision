"""Linux synthetic verification of virtual compaction; no real data mounted."""
import base64,hashlib,json,pathlib,shlex,subprocess
import qualify_range_reader_linux_ssh112 as base
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-virtual-storage-pipeline-controls-20261015'

def programs():
 job=base.JOB.replace('assert os.sched_getaffinity(0)=={2}','assert os.sched_getaffinity(0)=={0}').replace("'CPU_affinity':[2]","'CPU_affinity':[0]")
 anchor="env=dict(os.environ,PYTHONPATH='/output/deps',RBF_CONTROL_OUTPUT='/output/controls.json',PYTHONDONTWRITEBYTECODE='1')"
 assert job.count(anchor)==1
 job=job.replace(anchor,"(out/'synthetic-tmp').mkdir()\n"+anchor[:-1]+",TMPDIR='/output/synthetic-tmp')")
 anchor="result=subprocess.run([sys.executable,str(root/contract['test'])],env=env)"
 assert job.count(anchor)==1
 extra=anchor+"""
extra_results=[]
for test,expected in contract['extra_tests']:
 code='import sys,unittest,json;sys.path.insert(0,'+repr(str((root/test).parent))+');suite=unittest.defaultTestLoader.loadTestsFromName('+repr(pathlib.Path(test).stem+'.Controls')+');n=suite.countTestCases();assert n=='+str(expected)+';r=unittest.TextTestRunner(verbosity=1).run(suite);sys.exit(0 if r.wasSuccessful() else 1)'
 check=subprocess.run([sys.executable,'-c',code],env=env)
 assert check.returncode==0
 extra_results.append({'test':test,'tests':expected,'failures':0,'errors':0})
"""
 job=job.replace(anchor,extra)
 anchor="controls['source_pins']=contract['pins'];controls['status']='completed'"
 assert job.count(anchor)==1
 job=job.replace(anchor,anchor+";controls['extra_controls']=extra_results;controls['total_software_controls']=controls['tests_run']+sum(x['tests'] for x in extra_results)")
 supervisor=base.SUPERVISOR
 start=supervisor.index("for name in ('rbf-teacher-remaining-archive-inventory-20261015'")
 stop=supervisor.index('root.mkdir();',start)
 supervisor=supervisor[:start]+"""ids=subprocess.run(['docker','ps','-q'],capture_output=True,text=True,check=True).stdout.split()
for cid in ids:
 item=json.loads(subprocess.run(['docker','inspect',cid],capture_output=True,text=True,check=True).stdout)[0]
 cpus=item['HostConfig']['CpusetCpus'];assert cpus
 occupied=set()
 for section in cpus.split(','):
  ends=list(map(int,section.split('-')));occupied.update(range(ends[0],ends[-1]+1))
 assert 2 not in occupied,'CPU2 occupied'
"""+supervisor[stop:]
 supervisor=supervisor.replace("'--cpuset-cpus','2'","'--cpuset-cpus','0'").replace('assert 2 not in occupied','assert 0 not in occupied').replace('CPU2 occupied','CPU0 occupied')
 compile(job,'virtual_compactor_job','exec');compile(supervisor,'virtual_compactor_deploy','exec')
 return job,supervisor

def main():
 out=HERE/'virtual-storage-pipeline-linux-launch-20261015.json'
 assert not out.exists(),'preserve prior launch'
 job,supervisor=programs()
 local=[HERE/n for n in ('range_sqlite_candidate.py','check_range_sqlite_candidate.py',
     'scan_range_archive_binding_candidate.py','check_range_archive_binding_candidate.py',
     'compact_verified_pages_candidate.py','check_compact_verified_pages_candidate.py',
     'launch_rank2_range_binding_scan_ssh112.py','check_rank2_range_launch_gates.py',
     'run_virtual_teacher_storage_qualification.py','check_virtual_teacher_storage_qualification.py')]
 local += [ROOT/'tools/event_track_v2x'/n for n in ('verify_compact_teacher_collection.py','compact_teacher_reader.py','compact_teacher_database.py')]
 local += [ROOT/'transvision/models/event_track_v2x/compact_witness_storage.py']
 files={str(p.relative_to(ROOT)):p.read_bytes() for p in local}
 for p in pathlib.Path('/private/tmp/rbf-range-reader-linux-wheels-20261015').glob('*.whl'):files['wheels/'+p.name]=p.read_bytes()
 assert len(files)==16
 files['job.py']=job.encode();pins={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 rel=lambda n:str((HERE/n).relative_to(ROOT))
 contract={'pins':pins,'test':rel('check_range_sqlite_candidate.py'),'extra_tests':[(rel('check_range_archive_binding_candidate.py'),5),(rel('check_compact_verified_pages_candidate.py'),4),(rel('check_rank2_range_launch_gates.py'),4),(rel('check_virtual_teacher_storage_qualification.py'),3)],'image':base.IMAGE,'scientific_acceptance':False}
 payload={'root':REMOTE,'image':base.IMAGE,'contract':contract,'files':{n:{'data':base64.b64encode(v).decode(),'sha256':pins[n]} for n,v in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(supervisor)],input=json.dumps(payload),capture_output=True,text=True,timeout=330)
 terminal=json.loads(run.stdout.strip()) if run.returncode==0 else {}
 record={'returncode':run.returncode,'software_job_returncode':terminal.get('returncode'),'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,'launcher_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'remote_root':REMOTE,'scientific_acceptance':False,'real_large_database_qualified':False}
 out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
 if run.returncode or terminal.get('returncode')!=0:raise SystemExit(run.returncode or 1)
if __name__=='__main__':main()
