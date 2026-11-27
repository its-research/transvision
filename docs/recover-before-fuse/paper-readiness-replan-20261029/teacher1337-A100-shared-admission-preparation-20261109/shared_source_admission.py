"""Restore original1337 shared sources and verify bindings; never call numeric oracles."""
from pathlib import Path,PurePosixPath
import datetime,hashlib,importlib.util,json,os,platform,shutil,subprocess,sys,tarfile,time
import xml.etree.ElementTree as ET
API="http://10.100.35.118:8008"
DEST="http://10.100.34.118:8081"
IMAGE="gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
R=Path("/Volumes/Data/test/recover-before-fuse")
PLAN_SHA="0793ee88a20e4810cdfac59197152cf3d666f468d302c685f6fe0d9d394b40fd"
INPUT_SHA="5fc8aaf8fe0d78d1aa864b5860952aba43c1631e35a5594a800c865e0bb0e7de"
SOURCE_SHA="b0f8a69a11f9a677f55470af50834f59dc3d0f8f632aa488893cd6d864e19a47"
ASSETS=[dict(task="49fcf6f38b0b4377a11992d7efcd3a7f",key="teacher1337-common-supplement",size=139192320,sha="1a8b4760929762f62391358776f35d0caa9999d355c4fa3664b0992d8c40dd45",host="10.100.34.118:8081"),dict(task="5a76cc027970456f8e3b025dbc6d0e9b",key="cache-v2",size=3175128610,sha="43dc864cad46f4b85679ba9cb99e3da77321efeafe5bbbae17c2bd3d255f8a81",host="10.100.35.118:8081")]
WORKERS={"10.100.34.18-A100:gpu0,1,2,3":{0,1,2,3},"10.100.34.18-A100:gpu4,5,6,7":{4,5,6,7}}
RESERVE=8*1024**3
REPORT_ALLOWANCE=32*1024**2
SHARED_DECODED=3391708667
EXPECTED_BINDING={'seed':1337,'cache_admission_sha256':'71098b214cbfb5acb38918ea4f579cd9df601fbdfb1ffa49be6bdfd6d1e0f442','cache_manifest_sha256':'4882abe1c88c48559ba188afad45ef2d3be630dd5e79f90e265ea0bc6be39f7a','checkpoint_sha256':'ac5d41d918ff20d4779e3bbcdac37b203bcbfa9c779c53b8b67f222f98fe8dc4','schedule_sha256':'e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e','independently_admitted_forward_sha256':'71402340ff1f0ca3ff2bb32d9b6946b30c9560f7d49c0d412b03ceec53d46dc8','original_frozen_runtime_source_sha256':'038fa8118c9540d91073fbb8bf594fb6abefe8347f13bb69dfb006d27fcfda03','final_model_sha256':'17d56a5bf106c950a924d546cecc71fc882c8d0153d683ba0df6a8d8adbe3d6e','original_model_sha256':'0c8d359bebeea4c9230440fd986aa3314f247caf5adb15fc1e0ced7d777cd1c6','index_sha256':'93e7e3849dfdce2814c9a22510575dade16efd7a2fd5c6569f5074f0e3550816','training_byte_proof_sha256':'3c7018792640eb22231517cbc21dee3d304de4cf74f2b7c5fb8f313fd2c23a73','forward_byte_proof_sha256':'93e3de5649dc0672a772a2323a9f1de00c97c8ee8e3538f267c37cfe87a7d5cc','full_NN_numeric_completion_sha256':'71402340ff1f0ca3ff2bb32d9b6946b30c9560f7d49c0d412b03ceec53d46dc8','rows':229212,'original_cache_and_row_protocol_unchanged':True,'old_model_full_forest_acceptance_inherited':False,'full_forest_accepted':False,'upstream_cache_original_forward_admission_retained':True}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 with Path(p).open('x') as f:json.dump(d,f,indent=2);f.write('\n')
def safe(name):
 p=PurePosixPath(name)
 assert name and not p.is_absolute() and '..' not in p.parts and '\\' not in name and str(p)==name.rstrip('/'),name
 return p
def target(root,name):
 p=Path(root)/str(safe(name))
 assert not any(x.is_symlink() for x in [p,*p.parents]) and not p.exists(),str(p)
 p.parent.mkdir(parents=True,exist_ok=True)
 return p
def extract(tf,pins,destination):
 seen=set();directories=set()
 for member in tf:
  name=str(safe(member.name))
  if member.isdir():
   assert any(k.startswith(name+'/') for k in pins),'unexpected directory'
   assert name not in directories;directories.add(name);continue
  assert member.type in (tarfile.REGTYPE,tarfile.AREGTYPE) and name in pins and name not in seen,name
  pin=pins[name];assert member.size==pin['bytes'];dest=destination(name);h=hashlib.sha256();n=0
  with tf.extractfile(member) as inp,dest.open('xb') as out:
   for b in iter(lambda:inp.read(1024**2),b''):
    n+=len(b);assert n<=pin['bytes'];h.update(b);out.write(b)
   out.flush();os.fsync(out.fileno())
  assert n==pin['bytes'] and h.hexdigest()==pin['sha256'] and sha(dest)==pin['sha256'],name
  dest.chmod(0o444);seen.add(name)
 assert seen==set(pins),'missing archive members'
 return {'files':len(seen),'directories':len(directories)}
def validate_gpu(worker,rows,processes):
 assert worker in WORKERS and len(rows)==4 and len({r['uuid'] for r in rows})==4
 assert {r['minor'] for r in rows}==WORKERS[worker]
 assert all('A100' in r['name'] and r['memory_MiB']>=40960 for r in rows)
 assert not (set(processes)&{r['uuid'] for r in rows})
 return True
def disk_requirements(native_dev,root_dev):
 amounts={}
 for dev,size in [(native_dev,sum(a['size'] for a in ASSETS)+139056929),(root_dev,SHARED_DECODED)]:amounts[dev]=amounts.get(dev,0)+size
 return {k:v+RESERVE+REPORT_ALLOWANCE for k,v in amounts.items()}
def run(args):
 p=subprocess.run(args,capture_output=True,text=True,timeout=30);assert p.returncode==0,p.stderr[-1000:];return p.stdout
def resources(worker):
 assert platform.machine()=='x86_64' and platform.python_version()=='3.12.3'
 from importlib.metadata import version
 versions={n:version(n) for n in ['numpy','scipy','torch','clearml']}
 assert versions['numpy']=='1.26.4' and versions['scipy']=='1.14.1' and versions['torch'].split('+')[0]=='2.6.0'
 tree=ET.fromstring(run(['nvidia-smi','-q','-x']))
 rows=[{'uuid':g.findtext('uuid'),'minor':int(g.findtext('minor_number')),'name':g.findtext('product_name'),'memory_MiB':int(g.findtext('fb_memory_usage/total').split()[0])} for g in tree.findall('gpu')]
 processes=[x.strip() for x in run(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).splitlines() if x.strip()]
 validate_gpu(worker,rows,processes)
 native=Path('/clearml_agent_cache');assert native.is_dir() and not native.is_symlink()
 matches=[]
 for line in Path('/proc/self/mountinfo').read_text().splitlines():
  l,r=line.split(' - ',1);a=l.split();b=r.split();mount=a[4].replace('\\040',' ')
  if native==Path(mount) or native.is_relative_to(mount):matches.append((len(Path(mount).parts),mount,b[0]))
 mount=max(matches);assert mount[2] in ['ext4','xfs','btrfs']
 dev=native.stat().st_dev;overlay=Path('/').stat().st_dev;req=disk_requirements(dev,overlay)
 for path in [native,Path('/')]:assert shutil.disk_usage(path).free>req[path.stat().st_dev]
 mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()};assert mem['MemAvailable']>RESERVE
 assert not R.exists() and not any(x.is_symlink() for x in [R,*R.parents])
 return {'gpus':rows,'compute_processes':processes,'versions':versions,'native_filesystem':mount[2],'native_free_bytes':shutil.disk_usage(native).free,'root_free_bytes':shutil.disk_usage('/').free,'required_free_bytes_by_device':req,'MemAvailable':mem['MemAvailable'],'affinity_observed':sorted(os.sched_getaffinity(0)),'cpu.max':Path('/sys/fs/cgroup/cpu.max').read_text().strip(),'memory.max':Path('/sys/fs/cgroup/memory.max').read_text().strip(),'new_resource_caps':False,'GPU_disabled':False}
def download(spec,path):
 from clearml import Task
 from clearml.backend_api.session import Session
 from urllib.parse import urlsplit
 import requests
 t=Task.get_task(task_id=spec['task']);t.reload();a=t.artifacts[spec['key']]
 assert a.size==spec['size'] and a.hash==spec['sha'];u=urlsplit(a.url);assert u.scheme=='http' and u.netloc==spec['host']
 h=hashlib.sha256();n=0
 with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,180)) as response:
  assert response.status_code==200 and response.headers.get('Content-Encoding','identity')=='identity';response.raw.decode_content=False
  with path.open('xb') as out:
   for b in iter(lambda:response.raw.read(4*1024**2),b''):
    n+=len(b);assert n<=spec['size'];h.update(b);out.write(b)
   out.flush();os.fsync(out.fileno())
 assert n==spec['size'] and h.hexdigest()==spec['sha'] and sha(path)==spec['sha']
 return dict(task=spec['task'],key=spec['key'],bytes=n,sha256=h.hexdigest(),url=a.url)
def child(base):
 assert sys.platform=='linux' and not sys.flags.optimize
 supplement=base/'supplement';inputs=supplement/'inputs';sources=supplement/'provenance/sources.json'
 assert sha(inputs/'input-manifest.json')==INPUT_SHA and sha(sources)==SOURCE_SHA
 manifest=json.loads((inputs/'input-manifest.json').read_bytes());source=json.loads(sources.read_bytes());assert manifest['seed']==1337 and len(manifest['files'])==32692 and manifest['total_bytes']==3289972388 and len(source['files'])==51
 for e in manifest['files']:
  p=R/str(safe(e['name']));assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
 for name,pin in source['files'].items():assert (R/name).stat().st_size==pin['bytes'] and sha(R/name)==pin['sha256']
 directory=R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005';sys.path.insert(0,str(directory));spec=importlib.util.spec_from_file_location('original1337_admission_only',directory/'accept_final_refit_capacity_teacher.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 driver,refs=m.modules();assert refs['fresh'].ATOL==refs['fresh'].RTOL==refs['cache203'].ATOL==refs['cache203'].RTOL==1e-8
 checkpoint=R/'artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed1337/checkpoint';admission=refs['cache203'].CacheAdmission(1337,checkpoint)
 assert admission.binding==EXPECTED_BINDING
 assert len(admission.events)==46 and sum(len(e) for e in admission.events.values())==7445
 reference=supplement/'reference';rm=json.loads((reference/'reference-manifest.json').read_bytes());counts={}
 for e in rm['assets']:
  p=reference/(e['key']+'.jsonl');assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256']
  with p.open('rb') as f:
   for line in f:
    row=json.loads(line);s=row['sequence_id'];assert row['row']==counts.get(s,0);counts[s]=row['row']+1
 assert len(counts)==46 and sum(counts.values())==229212
 assert 'torch' not in sys.modules
 for name,pin in source['files'].items():assert sha(R/name)==pin['sha256']
 result={'source_files_full_SHA':51,'original_input_files_full_SHA':32692,'whole_schedule_sequences':46,'whole_schedule_events':7445,'factor_reference_rows':229212,'original_constructor_binding_exact':True,'numeric_oracle_called':False,'model_forward_executed':False,'torch_imported':False,'sequence_full_admission':False,'full_output_capacity_admitted':False,'binding':admission.binding}
 write(base/'reports/source-binding.json',result);print(json.dumps(result),flush=True)
def main():
 assert sys.platform=='linux' and not sys.flags.optimize
 from clearml import Task
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='teacher1337 A100 original shared source admission once',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=DEST)
 state={'at':datetime.datetime.now().astimezone().isoformat(),'task':task.id,'worker':os.environ.get('CLEARML_WORKER_ID'),'entry_SHA256':sha(__file__),'scientific_execution':False,'full_teacher_admission':False,'full_output_capacity_admitted':False,'automatic_retry':False};base=None;error=None;fallback=Path.cwd()/('source-admission-report-'+task.id+'.json')
 try:
  state['resources']=resources(state['worker']);base=Path('/clearml_agent_cache')/('rbf-teacher1337-source-admission-'+task.id);base.mkdir(exist_ok=False);(base/'reports').mkdir();(base/'supplement').mkdir();R.mkdir(parents=True,exist_ok=False)
  p=base/'write-control';payload=b'teacher1337 shared source writable disk control\n'
  with p.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
  assert p.read_bytes()==payload
  state['archives']=[download(ASSETS[0],base/'common.tar'),download(ASSETS[1],base/'cache.tar.gz')]
  with tarfile.open(base/'common.tar','r:') as tf:
   info=tf.getmember('transport-plan.json');assert info.isfile() and info.size<128*1024;data=tf.extractfile(info).read();assert hashlib.sha256(data).hexdigest()==PLAN_SHA
  plan=json.loads(data);assert plan['all_shared_files']==32754 and plan['cache']['sha256']==ASSETS[1]['sha']
  pins={e['member']:e for e in plan['files']};assert len(pins)==77;pins['transport-plan.json']={'bytes':len(data),'sha256':PLAN_SHA}
  def dest(name):
   return target(R,name[len('namespace/'):]) if name.startswith('namespace/') else target(base/'supplement',name)
  with tarfile.open(base/'common.tar','r:') as tf:state['supplement_readback']=extract(tf,pins,dest)
  manifest=json.loads((base/'supplement/inputs/input-manifest.json').read_bytes());prefix=plan['cache']['destination_parent'];cachepins={e['name'][len(prefix):]:e for e in manifest['files'] if e['name'].startswith(prefix)};assert len(cachepins)==32677
  with tarfile.open(base/'cache.tar.gz','r:gz') as tf:state['cache_readback']=extract(tf,cachepins,lambda name:target(R/prefix,name))
  subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--child',str(base)],stdout=(base/'reports/child.stdout.log').open('xb'),stderr=(base/'reports/child.stderr.log').open('xb'),check=True)
  result=json.loads((base/'reports/source-binding.json').read_bytes());assert result['original_constructor_binding_exact'] and not result['numeric_oracle_called']
  state.update(status='source_admission_completed',source_binding=result,source_inputs_preserved=True)
 except BaseException as e:error=e;state.update(status='failed_preserve_no_retry',error_type=type(e).__name__,error=str(e))
 finally:
  state['finished_at']=datetime.datetime.now().astimezone().isoformat();report=base/'reports/admission.json' if base and (base/'reports').is_dir() else fallback;write(report,state)
  files=sorted((base/'reports').iterdir()) if base and (base/'reports').is_dir() else [report]
  for p in files:
   assert p.is_file() and p.stat().st_size<16*1024**2
   assert task.upload_artifact('source-'+p.name,artifact_object=str(p),wait_on_upload=True,delete_after_upload=False,retries=0)
  print(json.dumps(state),flush=True)
 if error is not None:raise error
 task.close()
if __name__=='__main__':
 if len(sys.argv)==3 and sys.argv[1]=='--child':child(Path(sys.argv[2]))
 else:main()
