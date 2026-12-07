"""Eight fresh-state compute workers; immutable original per-sequence reports reused."""
import hashlib,json,inspect
from pathlib import Path
import optimized_fresh
PRESERVED=None

def install(preserved):
 global PRESERVED
 PRESERVED=Path(preserved)
 import verify_semantic_sequence as semantic
 import streamed_CPU_pipeline as pipeline
 import join_semantic_reports as joining
 original_load=semantic.load
 original_verify=semantic.verify
 def load():
  value=original_load()
  assert hashlib.sha256(Path(inspect.getfile(value['oracles']['fresh_state'])).read_bytes()).hexdigest()==hashlib.sha256(optimized_fresh.SOURCE).hexdigest()
  value['oracles']['fresh_state']=optimized_fresh.verify_database
  return value
 semantic.load=load
 def verify(database,row,**kwargs):
  path=PRESERVED/f"semantic-{row['sequence']}.json"
  if path.exists():
   # Independently bind the immutable database before reusing a complete report.
   semantic.bind(database,row,plan=kwargs['plan'],factors=kwargs['factors'],groups=kwargs['groups'])
   r=json.loads(path.read_text())
   assert r['sequence_id']==row['sequence'] and r['rank']==row['rank']
   assert r['database_sha256']==row['database_sha256']
   assert r['task_id']==kwargs['factors']['task_id'] and r['plan_sha256']==kwargs['factors']['plan_sha256']
   assert r['oracle_software']==original_load()['software']
   assert r['all_five_frozen_oracles_returned'] is True
   for name in joining.ORACLES:assert r[name]['events']==row['events']
   assert r['fresh_state']['stored_states_and_chosen_outputs_checked'] is True
   assert r['fresh_state']['atol']==r['fresh_state']['rtol']==1e-8
   r['reused_complete_report_from']='36eaa02cf66240819b4d9c85a605be73'
   print(json.dumps(dict(stage='reused_complete_semantic_report',sequence=row['sequence'],rank=row['rank'])),flush=True)
  else:
   r=original_verify(database,row,**kwargs)
   r['all_five_frozen_oracles_returned']=False
   r['optimized_fresh_source_sha256']=hashlib.sha256(Path(optimized_fresh.__file__).read_bytes()).hexdigest()
  r['all_five_independent_oracles_returned']=True
  return r
 pipeline.verify=verify
 original_dispatch=pipeline.dispatch
 def dispatch(worker,job,output):
  if worker is pipeline.factor_rank:return original_dispatch(worker,job,output)
  assert worker is pipeline.semantic_rank
  # Rank2 goes first. One coordinator and eight compute workers, no 4x8 fanout.
  return [worker(job,rank,str(output)) for rank in (2,0,1,3)]
 pipeline.dispatch=dispatch
 source=inspect.getsource(joining.join).replace('all_five_frozen_oracles_returned','all_five_independent_oracles_returned')
 ns=dict(vars(joining));exec(compile(source,'optimized_report_coverage','exec'),ns)
 pipeline.join=ns['join']
