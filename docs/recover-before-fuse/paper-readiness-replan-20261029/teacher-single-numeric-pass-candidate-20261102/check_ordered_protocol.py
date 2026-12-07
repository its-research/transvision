"""Synthetic protocol controls only; no real event, SQL oracle or model execution."""
from pathlib import Path
import copy,importlib.util,json
p=Path(__file__).with_name('guarded_single_pass.py')
s=importlib.util.spec_from_file_location('single_numeric_request_protocol',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=dict(component=1,charged_steps=2,operation={'kind':'probe'},probe_witness={'before_sha256':'a','after_sha256':'b'})
c={'remaining':3};cfg={'budget':4}
def original(record,context,config,loader):return dict(max_abs_error=1e-10,charged_steps=2,operation_kind='probe',signed_model_progress=0.3,raw_witnesses=('a','b'))
def fresh():
 x=m.OrderedRequests();x.guard(r,c,cfg,None);return x
cases=[]
def reject(name,fn):
 try:fn()
 except (AssertionError,ValueError):cases.append(dict(case=name,rejected=True));return
 raise AssertionError('not rejected: '+name)
x=fresh();x.start_numeric();a=x.recompute(original,r,c,cfg,None);proof=x.finish();assert proof['original_numeric_calls']==1 and a['signed_model_progress']==0.3
cases.append(dict(case='one_complete_recomputation',passed=True))
x=m.OrderedRequests();x.guard(r,c,cfg,None);x.guard(r,c,cfg,None);x.start_numeric();x.recompute(original,r,c,cfg,None);reject('duplicate_inputs_still_require_two_calls',x.finish);x.recompute(original,r,c,cfg,None);assert x.finish()['original_numeric_calls']==2
reject('finish_before_numeric',fresh().finish)
x=fresh();x.start_numeric();reject('missing_recomputation',x.finish)
for field in ['record','context','config']:
 x=fresh();x.start_numeric();rr,cc,ff=copy.deepcopy(r),copy.deepcopy(c),copy.deepcopy(cfg)
 if field=='record':rr['charged_steps']=3
 if field=='context':cc['remaining']=2
 if field=='config':ff['budget']=5
 reject(field+'_mismatch',lambda:x.recompute(original,rr,cc,ff,None))
x=fresh();x.start_numeric();x.recompute(original,r,c,cfg,None);reject('extra_numeric_call',lambda:x.recompute(original,r,c,cfg,None));x.finish();reject('repeat_finish',x.finish)
x=fresh();x.start_numeric();reject('late_guard_call',lambda:x.guard(r,c,cfg,None))
x=fresh();x.start_numeric()
def fail(*args):raise AssertionError('original numerical failure')
reject('original_numeric_failure_propagates',lambda:x.recompute(fail,r,c,cfg,None));assert x.completed_calls==0;reject('failed_numeric_not_consumed',x.finish)
x=m.OrderedRequests();rr=copy.deepcopy(r);rr['component']=2;x.guard(r,c,cfg,None);x.guard(rr,c,cfg,None);x.start_numeric();reject('reordered_requests',lambda:x.recompute(original,rr,c,cfg,None))
print(json.dumps(dict(controls=cases,control_count=len(cases),real_numeric_or_model_or_SQL_executed=False,full0087_control_executed=False,active_task_changed=False)))
