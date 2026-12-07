"""One diagnostic only: original two snapshots at the already located failure point."""
from pathlib import Path
import argparse,ast,faulthandler,hashlib,importlib.util,json,os,sqlite3,sys,time,traceback
R=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def emit(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def main():
 a=argparse.ArgumentParser();a.add_argument('--contract-sha',required=True);args=a.parse_args()
 faulthandler.enable(all_threads=True)
 assert sys.platform=='linux' and not sys.flags.optimize
 cp=Path('/job/contract.json');assert sha(cp)==args.contract_sha;c=json.loads(cp.read_bytes())
 assert c['kind']=='original0030_event12_component34_snapshot_diagnostic_once' and c['full_sequence_replay'] is False
 out=Path('/output');started=time.monotonic();emit(out/'started.json',{'at':time.time(),'contract_SHA':args.contract_sha,'CPU_affinity_observed':sorted(os.sched_getaffinity(0)),'new_resource_caps':False,'diagnostic_only':True})
 try:
  for name,spec in c['frozen_sources']['files'].items():
   f=R/name;assert f.stat().st_size==spec['bytes'] and sha(f)==spec['sha256']
  path=R/c['oracle_source'];assert sha(path)==c['oracle_SHA']
  text=path.read_text();node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='snapshot')
  assert hashlib.sha256(''.join(text.splitlines(keepends=True)[node.lineno-1:node.end_lineno]).encode()).hexdigest()==c['snapshot_function_SHA']
  spec=importlib.util.spec_from_file_location('original_unmodified_snapshot_diagnostic',path);oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
  assert oracle.ATOL==oracle.RTOL==1e-8
  reader=Path('/reader/compact_teacher_reader.py');assert sha(reader)==c['reader_SHA'];sys.path.insert(0,'/reader')
  from compact_teacher_reader import decode
  dbpath=Path('/data/state.sqlite');assert dbpath.stat().st_size==c['compact_bytes'] and sha(dbpath)==c['compact_SHA']
  db=sqlite3.connect(dbpath.as_uri()+'?mode=ro&immutable=1',uri=True);reports=[]
  try:
   for witness in c['witnesses']:
    raw=decode(db,witness['sha256']);assert len(raw)==witness['raw_bytes'] and hashlib.sha256(raw).hexdigest()==witness['sha256']
    value=json.loads(raw);assert json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()==raw
    assert value['sequence_id']=='0030' and value['nodes']==49 and value['prefix_count']==witness['prefix_count']
    print(json.dumps({'phase':'before_original_snapshot','witness':witness['name'],'SHA':witness['sha256'],'prefixes':value['prefix_count']}),flush=True)
    before=time.monotonic();tree=oracle.snapshot(value)
    item={'witness':witness['name'],'raw_SHA':witness['sha256'],'raw_bytes':len(raw),'snapshot_returned':True,'nodes':49,'prefixes':value['prefix_count'],'elapsed_seconds':time.monotonic()-before,'original_frozen_function_SHA':c['snapshot_function_SHA'],'diagnostic_only':True}
    reports.append(item);emit(out/('snapshot-'+witness['name']+'.json'),item);del tree
    print(json.dumps(item),flush=True)
  finally:db.close()
  assert len(reports)==2 and sha(dbpath)==c['compact_SHA'] and sha(cp)==args.contract_sha
  for name,spec in c['frozen_sources']['files'].items():assert sha(R/name)==spec['sha256']
  assert 'torch' not in sys.modules
  emit(out/'terminal.json',{'status':'completed','contract_SHA':args.contract_sha,'reports':reports,'elapsed_seconds':time.monotonic()-started,'original_function_and_input_unchanged':True,'diagnostic_only':True,'full_sequence_repaired':False,'scientific_acceptance':False,'existing_tasks_modified':False,'automatic_retry':False})
 except BaseException:
  emit(out/'failure.json',{'traceback':traceback.format_exc(),'automatic_retry':False,'originals_preserved':True});raise
if __name__=='__main__':main()
