"""Full46 serialization preparation after frozen independent report validation.

No training admission, target recomputation, upload or experiment dispatch.
"""
import argparse, hashlib, importlib.util, json, subprocess, sys, tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PINS={
 'join_collected_teacher_reports.py':'e2911d6e38d8668dbf94c1f5ec52017fd7f1aa2e20852c0eda40c24a5679b34e',
 'v2_priority_audit_reader_candidate.py':'e6c2d91d1ef0621296fe59a6aadcbec8af6b99bb6138d2ce5e5cb4ed36fae2c0',
 'verify_v2_priority_serialization_candidate.py':'8383fa595340d939e7b651999453d526af03f51be29ac11e162a866d93068487'}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def require(v,m):
 if not v:raise ValueError(m)
def load(name):
 p=ROOT/(name+'.py');require(sha(p)==PINS[p.name],'source drift')
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 require(not sys.flags.optimize,'normal Python required')
 a=argparse.ArgumentParser(__doc__)
 a.add_argument('--collection',required=True,type=Path)
 a.add_argument('--reports',required=True,nargs='+',type=Path)
 a.add_argument('--output',required=True,type=Path)
 x=a.parse_args()
 require(len(x.reports)==46 and len({p.resolve() for p in x.reports})==46,'exactly46 distinct reports required')
 out=x.output.absolute();require(out.is_relative_to('/Volumes/Data/test/recover-before-fuse'),'external output required')
 require(not any(p.is_symlink() for p in (out,*out.parents)),'ordinary external path required')
 for name,digest in PINS.items():require(sha(ROOT/name)==digest,'source drift: '+name)
 initial={str(p):sha(p) for p in [x.collection/'manifest.json',x.collection/'events.json',x.collection/'collection.json',*x.reports]}
 out.mkdir(exist_ok=False)
 joined=out/'validated-independent-join.json'
 subprocess.run([sys.executable,str(ROOT/'join_collected_teacher_reports.py'),'--runtime',str(ROOT/'full-independent-runtime'),'--collection',str(x.collection),'--reports',*[str(p) for p in x.reports],'--output',str(joined)],check=True)
 # Full frozen join has rebound complete collection, sources, paired gate and all reports.
 require(all(sha(Path(p))==h for p,h in initial.items()),'inputs changed during frozen join')
 events=json.loads((x.collection/'events.json').read_bytes())['events']
 require(len(events)==7445,'original full event coverage required')
 seqs=sorted({e['sequence_id'] for e in events});require(len(seqs)==46,'46 sequences required')
 manifest=json.loads((x.collection/'manifest.json').read_bytes())
 collection=json.loads((x.collection/'collection.json').read_bytes())
 require(collection['full_transport_readback'] is True,'full transport required')
 binding={**initial,str(joined):sha(joined)}
 reader=load('v2_priority_audit_reader_candidate');verifier=load('verify_v2_priority_serialization_candidate')
 rows=[]
 for sid in seqs:
  keys=[k for k in manifest if k.startswith('replay-rank') and k.endswith('-sequence'+sid)]
  require(len(keys)==1,'unique sequence artifact required');key=keys[0]
  archive=x.collection/key;require(sha(archive)==manifest[key]['hash'],'archive SHA differs')
  storage_path=x.collection/(key+'-storage');storage=json.loads(storage_path.read_bytes())
  require(sha(storage_path)==manifest[key+'-storage']['hash'],'storage SHA differs')
  members=[m for m in storage['members'] if m['path']=='audit.jsonl'];require(len(members)==1,'audit index required');m=members[0]
  folder=out/sid;folder.mkdir();audit=folder/'audit.jsonl';found=0
  with tarfile.open(archive,'r|gz') as tf:
   for entry in tf:
    if entry.name==storage['archive_member_root']+'/audit.jsonl':
     require(entry.isfile() and entry.size==m['bytes'] and found==0,'ordinary unique audit required');found+=1
     with tf.extractfile(entry) as src,audit.open('xb') as dst:
      for b in iter(lambda:src.read(8*1024**2),b''):dst.write(b)
  require(found==1 and sha(audit)==m['sha256'],'audit SHA differs')
  args=dict(sequence=sid,event_ids=[e['event_id'] for e in events if e['sequence_id']==sid],feature_recipe='causal-component-search-state-priority-v1',target_recipe='signed_weighted_model_decision_bound_reduction_per_charged_step_v1')
  groups=folder/'groups.jsonl';export=reader.export_stream(audit,groups,expected_sha256=m['sha256'],**args)
  checked=verifier.verify(audit,groups,audit_sha256=m['sha256'],groups_sha256=export['groups_sha256'],**args)
  rows.append(dict(sequence_id=sid,export=export,independent_serialization=checked))
  (folder/'serialization.json').write_text(json.dumps(rows[-1],indent=2)+'\n')
 require(all(sha(Path(p))==h for p,h in binding.items()),'bound input changed')
 for name,digest in PINS.items():require(sha(ROOT/name)==digest,'source changed')
 result=dict(sequences=rows,events=sum(r['export']['events'] for r in rows),binding=binding,priority_training_admitted=False,full_teacher_scientific_acceptance=False)
 require(result['events']==7445,'full event total differs')
 with (out/'full-serialization.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps({'sequences':46,'events':7445,'priority_training_admitted':False}))
if __name__=='__main__':main()
