"""Compare original/candidate on committed event83; one bounded cold-cache root. Never executes failed event84 or changes original data."""
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import datetime,hashlib,json,math,os,re,sqlite3,subprocess,sys,time,traceback
import numpy as np
from load_exact_state_kernel_raw_v2 import build
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
FORENSICS=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit4-failed-forensics-20261027/failure-preservation-and-forensics.json'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def metadata(db,component,handle,reference,cfg):
 p=f'pc{component}_prefixes';o=f'pc{component}_observations';query=f'''WITH RECURSIVE chain(h) AS (SELECT ? UNION ALL SELECT p.parent FROM {p} p JOIN chain c ON p.h=c.h WHERE p.parent IS NOT NULL) SELECT p.h,p.root,o.score,o.state_us FROM chain c JOIN {p} p ON p.h=c.h JOIN {o} o ON o.i=p.depth-1 ORDER BY p.depth DESC''';groups={}
 for h,root,score,state_us in db.execute(query,(handle,)):
  g=groups.setdefault(root,{'last_handle':h,'observations':0,'maximum_score':-math.inf,'last_us':-1,'score':-math.inf});g['observations']+=1;g['maximum_score']=max(g['maximum_score'],score);g['last_us']=max(g['last_us'],state_us);g['score']=max(g['score'],score*cfg['survival_per_second']**(max(0,reference-state_us)/1e6))
 return groups
def run_kernel(module,source,component,handle,groups,cfg,sequence,reference,*,cold=None):
 db=sqlite3.connect(':memory:',uri=True)
 try:
  db.execute('ATTACH DATABASE ? AS sealed',(source.resolve().as_uri()+'?mode=ro&immutable=1',))
  db.execute(f'CREATE TEMP VIEW prefixes AS SELECT * FROM sealed.pc{component}_prefixes');db.execute(f'CREATE TEMP VIEW observations AS SELECT * FROM sealed.pc{component}_observations')
  db.execute('CREATE TEMP TABLE states(h INTEGER PRIMARY KEY,payload BLOB NOT NULL)');db.execute('CREATE TEMP TABLE wanted(h INTEGER PRIMARY KEY)');db.executemany('INSERT INTO wanted VALUES(?)',[(g['last_handle'],) for g in groups.values()])
  db.execute(f'INSERT INTO states SELECT s.h,s.payload FROM sealed.pc{component}_states s JOIN wanted w ON w.h=s.h');assert db.execute('SELECT count(*) FROM states').fetchone()[0]==len(groups),'sealed branch terminal state is missing'
  if cold is not None:db.execute('DELETE FROM states WHERE h=?',(cold,))
  kernel=module.ExactStateKernel();kernel.db=db;kernel.cache=OrderedDict();kernel.row_cache=OrderedDict();kernel.state_updates=0;kernel.sequence_id=sequence;kernel.config=SimpleNamespace(state=SimpleNamespace(**cfg['state']),prefix_cache_entries=cfg['prefix_cache_entries'])
  start=time.monotonic();cpu=time.process_time();result=kernel._predict(handle,reference);wall=time.monotonic()-start;used=time.process_time()-cpu
  assert kernel.state_updates<=cfg['state']['max_replay_operations']==65536
  return {'outputs':result,'wall_seconds':wall,'CPU_seconds':used,'state_updates':kernel.state_updates,'result_SHA256':hashlib.sha256(canonical(result)).hexdigest(),'states_materialized_in_memory':db.execute('SELECT count(*) FROM states').fetchone()[0]}
 finally:db.close()
def main():
 assert not sys.flags.optimize
 for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:assert os.environ.get(key)=='1'
 proof=json.loads(FORENSICS.read_bytes());assert proof['all10_registered_artifacts_full_SHA_readback'] and proof['logical_SQLite_observation']['committed_event_rows']==84 and not proof['journals_retained']
 rec=next(r for r in proof['members'] if r['member'].endswith('sequence-0.sqlite'));source=Path(rec['copied_path']);assert sha(source)==rec['sha256']
 pressure=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);free=int(re.search(r'free percentage:\s*(\d+)%',pressure).group(1))
 if free<40:print(json.dumps({'executed':False,'reason':'memory admission below40percent','free_percentage':free}));return
 out=P/'committed-branch-control-raw-loader-v2-once';assert not out.exists();out.mkdir()
 original,old_ast=build('original');candidate,new_ast=build('candidate');assert {k for k in old_ast if old_ast[k]!=new_ast[k]}=={'kernel:_predict'}
 binding={'at':datetime.datetime.now().astimezone().isoformat(),'source_forensics_sha256':sha(FORENSICS),'physical_source_database_sha256':rec['sha256'],'entry_sha256':sha(__file__),'loader_sha256':sha(P/'load_exact_state_kernel_raw_v2.py'),'candidate_preparation_sha256':sha(P/'candidate-preparation.json'),'exact_original_math_and_charge_AST':old_ast,'candidate_AST':new_ast,'memory_free_percentage':free,'source_is_read_only_attached_to_ephemeral_in_memory_state_overlays':True,'failed_event84_not_executed':True,'cap':65536,'automatic_retry':False}
 (out/'binding.json').write_text(json.dumps(binding,indent=2)+'\n');db=sqlite3.connect(source.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 try:
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};pred,audit=map(json.loads,db.execute('SELECT prediction,audit FROM events WHERE ordinal=83').fetchone());cfg=meta['config'];reference=pred['box_reference_timestamp_us'];sequence=meta['sequence_id'];results=[];cold_options=[];warm_roots=warm_nonemittable=0;expired=0
  for summary in audit['components']:
   for branch in summary['branches']:
    if summary['expired_output_only']:
     assert branch['state_sha256']==hashlib.sha256(canonical([])).hexdigest();expired+=1;continue
    component=summary['component'];handle=branch['handle'];groups=metadata(db,component,handle,reference,cfg['state']);warm_roots+=len(groups)
    for root,g in groups.items():
     discard=g['maximum_score']<cfg['state']['birth_score'] or g['score']<cfg['state']['prune_score'] or max(0,reference-g['last_us'])>cfg['state']['max_age_us'];warm_nonemittable+=bool(discard)
     if g['maximum_score']<cfg['state']['birth_score'] and 2<=g['observations']<=64:cold_options.append({'component':component,'branch':handle,'root':root,**g})
    old=run_kernel(original,source,component,handle,groups,cfg,sequence,reference);new=run_kernel(candidate,source,component,handle,groups,cfg,sequence,reference)
    assert canonical(old['outputs'])==canonical(new['outputs'])
    results.append({'component':component,'handle':handle,'identity_roots':len(groups),'output_count':len(old['outputs']),'original':{k:v for k,v in old.items() if k!='outputs'},'candidate':{k:v for k,v in new.items() if k!='outputs'},'output_bytes_exact':True})
  assert results and cold_options
  chosen=max(cold_options,key=lambda g:(g['observations'],-g['component'],-g['root']));assert chosen['observations']*(chosen['observations']+1)//2<65536
  groups=metadata(db,chosen['component'],chosen['branch'],reference,cfg['state']);old=run_kernel(original,source,chosen['component'],chosen['branch'],groups,cfg,sequence,reference,cold=chosen['last_handle']);new=run_kernel(candidate,source,chosen['component'],chosen['branch'],groups,cfg,sequence,reference,cold=chosen['last_handle']);assert canonical(old['outputs'])==canonical(new['outputs']) and old['state_updates']>0 and new['state_updates']==0
  assert sha(source)==rec['sha256'] and sha(FORENSICS)==binding['source_forensics_sha256'] and sha(P/'candidate-preparation.json')==binding['candidate_preparation_sha256'];assert sha(P/'load_exact_state_kernel_raw_v2.py')==binding['loader_sha256']
  result={'at':datetime.datetime.now().astimezone().isoformat(),'committed_event_ordinal':83,'committed_branch_visits_compared':len(results),'caller_expired_branches_preserved_without_invoking_predict':expired,'actual_predict_root_visits':warm_roots,'nonemittable_root_visits_by_unchanged_rules':warm_nonemittable,'warm_branch_results':results,'all_warm_and_cold_outputs_byte_exact':True,'bounded_cold_root':chosen,'cold_original':{k:v for k,v in old.items() if k!='outputs'},'cold_candidate':{k:v for k,v in new.items() if k!='outputs'},'state_updates_saved_in_bounded_cold_root':old['state_updates']-new['state_updates'],'math_and_charge_functions_unchanged':True,'original_cap_65536_preserved':True,'source_archive_and_database_unmodified':True,'failed_event84_replayed':False,'failure_next_event_resolved':False,'whole_sequence_end_to_end_equivalence':False,'full_sequence_or_A_K_accepted':False,'formal_same_resource_cost_claim':False,'scope':'all original nonexpired branches of committed event83, warm state-cache serialization equivalence plus one <=64-observation cold nonemittable root; no failed event or model rerun','automatic_retry':False}
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'warm_branch_visits':len(results),'expired_branches':expired,'outputs_byte_exact':True,'cold_history_observations':chosen['observations'],'cold_state_updates_original':old['state_updates'],'cold_state_updates_candidate':new['state_updates'],'failed_event_replayed':False,'failure_next_event_resolved':False}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'error':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
 finally:db.close()
if __name__=='__main__':main()
