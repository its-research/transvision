import ast,copy,hashlib,importlib.util,json,sqlite3,sys,tempfile
from pathlib import Path
root=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005')
sys.path[:0]=[str(root),str(Path('tools/event_track_v2x').resolve())]
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
c=load('frozen_collector_control',root/'collect_final_refit_capacity_teacher.py')
v=load('compact_native_control',Path('tools/event_track_v2x/verify_compact_teacher_native_rows.py'))
assert c.sha(root/'collect_final_refit_capacity_teacher.py')=='6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98'
tree=ast.parse((root/'test_final_refit_teacher_collection.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='two_sequence_envelope')
ns=dict(Path=Path,hashlib=hashlib,json=json,sqlite3=sqlite3);exec(compile(ast.Module(body=[node],type_ignores=[]),str(root/'test_final_refit_teacher_collection.py'),'exec'),ns)
checks=[]
for mutation in ('none','truncated_jsonl','sql_mismatch','timing_order','final_chain','event_timestamp','causal_request'):
 with tempfile.TemporaryDirectory() as tmp:
  p=Path(tmp).resolve();events,natives,binding=ns['two_sequence_envelope'](c,p)
  old=c.assemble(events,natives,p/'reference',expected_events=2,expected_sequences=['s0','s1'],fixture=False,binding=binding)
  native=natives['s0'];ev=[events[0]]
  plan=json.loads((native/'plan.json').read_bytes());receipt=json.loads((native/'receipt.json').read_bytes())
  with sqlite3.connect(native/'trace.sqlite') as db:
   if mutation=='truncated_jsonl':(native/'predictions.jsonl').write_bytes(b'')
   if mutation=='sql_mismatch':db.execute("UPDATE events SET prediction=?",(b'{}',))
   if mutation=='timing_order':
    raw=v.canonical([dict(event=1,seconds=0.)]);(native/'timings.json').write_bytes(raw);receipt['files']['timings.json']=hashlib.sha256(raw).hexdigest()
   if mutation=='final_chain':
    state=json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0]);state['audit_sha256']='f'*64;db.execute("UPDATE meta SET v=? WHERE k='state'",(v.canonical(state),))
   if mutation=='event_timestamp':
    ev=copy.deepcopy(ev);ev[0]['decision_us']+=1;plan['events_sha256']=hashlib.sha256(v.canonical(ev)).hexdigest()
   if mutation=='causal_request':
    audit=json.loads(db.execute('SELECT audit FROM events').fetchone()[0]);audit['cache_ingestion']['request_sha256']='e'*64;raw=v.canonical(audit);db.execute('UPDATE events SET audit=?',(raw,));(native/'audit.jsonl').write_bytes(raw+b'\n');receipt['files']['audit.jsonl']=hashlib.sha256(raw+b'\n').hexdigest()
    state=json.loads(db.execute("SELECT v FROM meta WHERE k='state'").fetchone()[0]);state['audit_sha256']=hashlib.sha256(raw).hexdigest();db.execute("UPDATE meta SET v=? WHERE k='state'",(v.canonical(state),))
   try:
    result=v.verify_native_rows(db,plan,receipt,ev,lambda name:(native/name).open('rb'))
   except ValueError as e:
    assert mutation!='none';checks.append({'control':mutation,'rejected':str(e)})
   else:
    assert mutation=='none';assert result['events']==old['completed_events']//2 and result['labels']==old['labels']//2;checks.append({'control':'positive_frozen_reference','passed':True})
print(json.dumps({'controls':checks,'scientific_acceptance':False},indent=2))
