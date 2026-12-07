"""Linux independent-reader synthetic controls using existing readonly runtime."""
import base64,hashlib,json,pathlib,shlex,subprocess
import launch_real_virtual_storage_ssh112 as real
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REMOTE='/home/lbin/rbf-cached-teacher-reader-controls-20261015'

def programs():
 prefix=real.JOB[:real.JOB.index('binding_raw=')]
 prefix=prefix.replace('os.sched_getaffinity(0)=={0}','os.sched_getaffinity(0)=={2}').replace('(8*1024**3,8*1024**3)','(64*1024**2,64*1024**2)').replace('signal.alarm(14400)','signal.alarm(240)')
 job=prefix+"""
(out/'tmp').mkdir();os.environ['TMPDIR']='/output/tmp'
sys.path.insert(0,'/job/tools/event_track_v2x')
sys.path.insert(0,'/job/docs/recover-before-fuse/teacher-compact-storage-20261014')
import unittest
suite=unittest.defaultTestLoader.loadTestsFromName('check_cached_teacher_reader_candidate.Controls')
assert suite.countTestCases()==5
result=unittest.TextTestRunner(verbosity=1).run(suite)
assert result.wasSuccessful()
record={'status':'completed','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'source_pins':p['source_pins'],'software_result_sha256':c['software_result_sha256'],'memory_peak_bytes':int((cg/'memory.peak').read_text()),'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,'scope':'synthetic bounded legacy-payload cache only; no real data performance or teacher numerical acceptance','scientific_acceptance':False}
raw=json.dumps(record,indent=2).encode();(out/'controls.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest(),'scientific_acceptance':False}))
"""
 supervisor,deploy=real.programs()
 supervisor=supervisor.replace("'--cpuset-cpus','0'","'--cpuset-cpus','2'").replace("'--network','host'","'--network','none'").replace('(8*1024**3,8*1024**3)','(64*1024**2,64*1024**2)')
 deploy=deploy.replace('assert 0 in os.sched_getaffinity(0)','assert 2 in os.sched_getaffinity(0)').replace('assert 0 not in occupied','assert 2 not in occupied').replace('CPU0 occupied','CPU2 occupied')
 anchor=" with (root/name).open('xb') as f:f.write(raw)"
 assert deploy.count(anchor)==1
 deploy=deploy.replace(anchor," (root/name).parent.mkdir(parents=True,exist_ok=True)\n"+anchor)
 compile(job,'independent_reader_controls','exec');compile(supervisor,'reader_supervisor','exec');compile(deploy,'reader_deploy','exec')
 return job,supervisor,deploy

def main():
 out=HERE/'cached-teacher-reader-linux-launch-20261015.json';assert not out.exists()
 job,supervisor,deploy=programs()
 contract=json.loads((HERE/'real-virtual-storage-contract-20261015.json').read_bytes())
 contract['scope']='offline synthetic bounded payload cache controls only'
 contract['resource_contract'].update(CPU_affinity=[2],wall_seconds=300,max_compact_bytes=4*1024**2,max_output_representations_bytes=64*1024**2)
 paths=[HERE/'check_cached_teacher_reader_candidate.py',ROOT/'tools/event_track_v2x/compact_teacher_cached_reader_candidate.py',ROOT/'tools/event_track_v2x/compact_teacher_reader.py',ROOT/'tools/event_track_v2x/verify_compact_teacher_collection.py']
 files={str(path.relative_to(ROOT)):path.read_bytes() for path in paths}
 files.update({'job.py':job.encode(),'supervisor.py':supervisor.encode()});pins={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
 payload={'root':REMOTE,'code_root':real.CODE_ROOT,'contract':contract,'source_pins':pins,'request':{'source_pins':pins},'files':{n:{'data':base64.b64encode(v).decode(),'sha256':pins[n]} for n,v in files.items()}}
 run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
 record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'source_pins':pins,'remote_root':REMOTE,'scientific_acceptance':False}
 out.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
 if run.returncode:raise SystemExit(run.returncode)
if __name__=='__main__':main()
