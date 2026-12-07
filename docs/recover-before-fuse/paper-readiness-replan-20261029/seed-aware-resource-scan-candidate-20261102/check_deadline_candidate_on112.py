import ast,hashlib,json,pathlib,subprocess,types,datetime
P=pathlib.Path(__file__).parent
old=P/'scan_paper_resources_seed_inputs_repetitions_candidate.py';new=P/'scan_paper_resources_deadline_candidate.py'
a=ast.parse(old.read_bytes());b=ast.parse(new.read_bytes())
def other(tree):return [ast.dump(n,include_attributes=False) for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!='run_stage_with_eta']
assert other(a)==other(b)
def trial(tree,completed=False,timeout=2.5):
 clock=types.SimpleNamespace(value=0.0);state={'reads':0,'killed':False,'waited':False}
 class File:
  def __enter__(self):return self
  def __exit__(self,*args):return False
  def read(self,n):
   state['reads']+=1;clock.value+=1
   return b'ordinary log\n' if state['reads']<=5 else b''
 class FakePath:
  def __init__(self,*args):pass
  def open(self,*args,**kwargs):return File()
 class Child:
  returncode=0
  def poll(self):return 0 if completed else None
  def kill(self):state['killed']=True
  def wait(self,**kwargs):state['waited']=True;return 0
 fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_stage_with_eta')
 ns={'Path':FakePath,'subprocess':types.SimpleNamespace(Popen=lambda *args,**kw:Child(),TimeoutExpired=subprocess.TimeoutExpired),'time':types.SimpleNamespace(monotonic=lambda:clock.value),'json':json,'datetime':datetime}
 exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual function>','exec'),ns)
 try:r=ns['run_stage_with_eta'](['fixture'],{},'stdout','stderr',timeout,job_id='synthetic',stage='fixture');state['return']=r
 except subprocess.TimeoutExpired:state['timeout']=True
 state['clock']=clock.value;return state
old_live=trial(a);new_live=trial(b);assert old_live['timeout'] and new_live['timeout'];assert old_live['reads']==6 and new_live['reads']==3;assert new_live['killed'] and new_live['waited']
for tree in (a,b):
 done=trial(tree,True);assert done['return']==0 and not done['killed']
zero=trial(b,False,0);assert zero['timeout'] and zero['reads']==0
result={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'original_sha256':hashlib.sha256(old.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(new.read_bytes()).hexdigest(),'all_other_top_level_AST_identical':True,'continuous_log_old':old_live,'continuous_log_candidate':new_live,'already_exited_child_preserved':True,'zero_deadline_live_child_enforced':True,'actual_process_or_task_signalled':False,'model_data_or_measurements_executed':False,'synthetic_only':True,'candidate_not_integrated_or_published':True}
(P/'deadline-controls.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
