"""Integer fixtures and source readback only, no numerical intervention."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prior_active_integer_mask_controls',P/'prior_active_search_mask.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def ok(name):checks.append(name)
def reject(name,fn):
 try:fn()
 except (AssertionError,KeyError):ok(name)
 else:raise AssertionError(name)
mask=dict(component=41,prior_nodes=3,prior_active_root_classes=[[0,1,1],[0,0,2]],source_active_handles=[3,6],mask_axis='search_promotion_only',legal_action_decoder_must_not_consume_this_mask=True)
for roots,expected,label in [((),True,'empty region contains both classes'),((0,),True,'common ancestor remains searchable'),((0,1),True,'short compatible prefix remains searchable'),((0,0),True,'second compatible prefix remains searchable'),((0,1,1),True,'first exact old class retained'),((0,0,2),True,'second exact old class retained'),((0,1,2),False,'old-history mismatch blocked for search promotion'),((0,1,1,3),True,'incoming new root choice does not restrict legal old class'),((0,1,1,0),True,'incoming old root attachment remains allowed'),((0,1,2,3),False,'new suffix cannot erase old-history mismatch')]:
 assert m.compatible_search_prefix(mask,roots)==expected;ok(label)
reject('noncanonical mutable root sequence rejected',lambda:m.compatible_search_prefix(mask,[0,1,1]))
reject('bool is not integer root',lambda:m.compatible_search_prefix(mask,(False,)))
reject('future ancestor root rejected',lambda:m.compatible_search_prefix(mask,(1,)))
x=copy.deepcopy(mask);x['mask_axis']='action_domain';reject('mask cannot be declared legal action restriction',lambda:m.compatible_search_prefix(x,(0,)))
x=copy.deepcopy(mask);x['legal_action_decoder_must_not_consume_this_mask']=False;reject('common legal action domain required',lambda:m.compatible_search_prefix(x,(0,)))
def prefix_path(choices):
 rows=[[0,None,0,None,None,None,'[]','root']];roots=[]
 for i,c in enumerate(choices):
  root=i if c==-1 else roots[c];roots.append(root);rows.append([i+1,i,i+1,c,root,None,'[]',str(i+1)])
 return rows
assert m.parent_root_path(prefix_path([-1,0,0]),3)==m.parent_root_path(prefix_path([-1,0,1]),3)==(0,0,0);ok('equivalent parent encodings compare identity-root class rather than choice tuple')
rows=prefix_path([-1,0,1]);rows[3][4]=2;reject('stored integer root must derive from legal parent path',lambda:m.parent_root_path(rows,3))
rows=prefix_path([-1,0,1]);rows[3][1]=3;reject('cycle rejected',lambda:m.parent_root_path(rows,3))
rows=prefix_path([-1,0,1]);rows[2][2]=3;reject('depth gap rejected',lambda:m.parent_root_path(rows,3))
source=json.loads((P/'prior-active-mask-source-readback.json').read_bytes());v=source['mask'];assert v['prior_nodes']==175 and len(v['prior_active_root_classes'])==3;ok('real mask uses all3 event9 active root classes')
assert len(source['initial_existing_prefix_classifications'])==474;ok('all474 existing prefix paths source checked')
assert source['current_event_output_GT_weights_or_future_suffix_not_used_for_mask'];ok('source mask constructor has no current chosen-output or GT argument')
assert not source['new_numeric_search_action_or_model_or_GT_execution'];ok('real source preparation is not a numerical counterfactual')
assert not any(k in __import__('sys').modules for k in ('torch','numpy'));ok('no numerical runtime or model imports')
def ref(f):
 b=f.read_bytes();return dict(path=str(f.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
r=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='prior_active_search_only_mask_integer_controls_v1',passed=len(checks),checks=checks,mask_source=ref(P/'prior-active-mask-source-readback.json'),mask_constructor=ref(P/'prior_active_search_mask.py'),numeric_counterfactual_executed=False,full_control_entry_ready=False)
with (P/'integer-mask-controls.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),numeric_counterfactual_executed=False)))
