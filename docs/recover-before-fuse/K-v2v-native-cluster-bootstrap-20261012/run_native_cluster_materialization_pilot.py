import importlib.util,json,subprocess,os,hashlib,shutil
from pathlib import Path
from tools.event_track_v2x import evaluate_v2v4real_native_vehicle as w
repo=Path('/Users/lbin/transvision');root=repo/'docs/recover-before-fuse/K-v2v-native-cluster-bootstrap-20261012/native-engine-pilot-v2';root.mkdir(exist_ok=False)
source=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference');w.source_evidence(source)
p=root.parent/'materialize_native_cluster_draw.py';spec=importlib.util.spec_from_file_location('staging',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=root/'original';base.mkdir();data={role:{} for role in ['GT','prediction']}
for sid,n in w.SEQUENCES.items():
 for role in data:
  data[role][sid]=[]
  for frame in range(n):
   obj={'track_id':1,'class_label':'vehicle','box_hwlxyzry':[4.,4.,4.,8. if role=='prediction' and sid=='0000' else 0.,0.,10.,0.],'bbox_2d':[0.,0.,100.,100.]}
   if role=='prediction':obj['score']=.9
   data[role][sid].append({'sequence_id':sid,'frame_index':frame,'objects':[obj] if frame<2 else []})
w.write_native([f for seq in data['GT'].values() for f in seq],base/m.GT,False);w.write_native([f for seq in data['prediction'].values() for f in seq],base/m.PRED,True)
(base/m.SEQMAP).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/w.SEQMAP,base/m.SEQMAP)
hashes={str(f.relative_to(base)):m.digest(f) for f in base.rglob('*') if f.is_file()}
idx=[8,0,8,3,2,0,1,8,4];draw=root/'draw';receipt=m.materialize(base,draw,idx,hashes)
env=dict(os.environ,NUMBA_DISABLE_JIT='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(root/'mpl'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
results={}
for label,work in [('original',base),('draw',draw)]:
 command=[os.sys.executable,str(Path(w.__file__).resolve()),'--backend','--source',str(source),'--output',str(work)]
 run=subprocess.run(command,text=True,capture_output=True,env=env,timeout=120)
 (root/(label+'.log')).write_text(run.stdout+'\n'+run.stderr)
 assert run.returncode==0,(label,run.stderr)
 results[label]=json.loads((work/'backend-result.json').read_text())
assert results['draw']['metrics']['AMOTA']<results['original']['metrics']['AMOTA']
w.source_evidence(source)
report={'source':w.source_evidence(source),'staging_source_sha256':m.digest(p),'indices':idx,'metrics':results,'both_native_runs_exit_zero':True,'duplicated_bad_sequence_changes_native_metric':True,'synthetic_only':True,'same_track_id_across_slots_does_not_merge_sequences':True,'formal_bootstrap_executed':False,'full_K_acceptance':False,'logs':{f.name:m.digest(f) for f in root.glob('*.log')}}
(root/'qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
