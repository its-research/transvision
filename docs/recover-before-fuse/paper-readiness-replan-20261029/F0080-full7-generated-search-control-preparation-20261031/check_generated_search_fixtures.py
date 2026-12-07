"""Generated operations against frozen independent references on tiny fixtures only."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
F=P.parent/'F0080-same-preallocation-state-input-inventory-20261031'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def ref(path):
 b=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
pins=json.loads((F/'baseline-original-oracle-pins.json').read_bytes())
for pin in pins.values():assert ref(Path(pin['path']))==pin
trajectory=load('original_frozen_generator_fixture_reference',pins['trajectory']['path']);numeric=trajectory.numeric;action=load('original_action_generator_fixture_reference',pins['action_capacity']['path']);g=load('prepared_generator_synthetic_only',P/'generated_search.py')
checks=[]
def ok(label):checks.append(label)
def reject(label,fn):
 try:fn()
 except AssertionError:ok(label)
 else:raise AssertionError(label)
config=dict(max_prefix_nodes=256,max_total_prefix_nodes=4096,max_total_frontier=256,max_decision_nodes=4096,state=dict(active_limit=1,max_frontier=64,expansion_budget=3,paper_action_budget=4096,paper_action_frontier=8192))
def fixture(cid=41,n=3):
 seq='fixture-'+str(cid)
 value=dict(kind='exclusive_raw_kernel_search_snapshot_v1',sequence_id=seq,nodes=n,revision=0,prefix_count=1,active=[],frontier=[0],prefixes=[[0,None,0,None,None,None,'[]',numeric.tree_module.digest(['persistent-forest-root',seq])]],slots=[[0,i] for i in range(n)],factors=[[[-1,-2.]]]+[[[-1,-2.],[0,-.1]] for i in range(1,n)])
 k=g.Kernel(value,numeric);h=0
 for i in range(n):h=k.child(h,-1,256)
 k.promote(1,seed=h);return k.value
initial=fixture();k=g.Kernel(initial,numeric);h=k.child(0,-1,256);assert h==1 and k.value['prefix_count']==4;ok('existing immutable prefix reused with no new storage')
prior=dict(component=41,prior_nodes=2,prior_active_root_classes=[[0,1]],mask_axis='search_promotion_only',legal_action_decoder_must_not_consume_this_mask=True)
params=dict(initial={41:initial},catalog=[dict(component=41,live=True,prefix_count=4)],scopes={41:[0,1,2]},proposals={41:[0]},completion_bases={41:{0}},config=config,numeric=numeric)
base=g.run_search(**params);control=g.run_search(**params,mask=prior)
assert base['charged_steps']==control['charged_steps']==3 and base['remaining']==control['remaining']==0;ok('full greedy suffix charged including reused prefix steps')
assert base['states'][41]['factors']==control['states'][41]['factors']==initial['factors'];ok('raw factors unchanged across arms')
assert base['states'][41]['slots']==control['states'][41]['slots']==initial['slots'];ok('original source/frame slots unchanged across arms')
assert base['states'][41]['active']!=control['states'][41]['active'] and control['states'][41]['active']==initial['active'];ok('search-promotion mask prevents only incompatible old-root class activation')
assert control['states'][41]['frontier']==[0] and control['blocked_search_promotions'][41];numeric.snapshot(control['states'][41]);ok('blocked seed retains full residual covering region and exact cut')
for t in base['trace']:
 before=base['objects'][t['before_sha256']];after=base['objects'][t['after_sha256']]
 done,limited=numeric.operation_result(before,after,numeric.snapshot(before),numeric.snapshot(after),t['operation'],1,256,64)
 assert done==t['charged_search_steps'] and limited==t['resource_limited']
ok('generated unmasked operations pass unchanged frozen independent operation verifier')
for label,run in [('baseline',base),('control',control)]:
 out=g.run_common_actions(run,{41:[0,1,2]},{41:3},config,numeric,action);report=out['reports'][41]
 assert report['common_legal_action_domain'] and report['action_space']=='all_supported_legal_histories'
 assert report['action_search_steps']<=4096 and report['conditional9D_state_not_recomputed'];ok(label+' uses unchanged original full supported legal action decoder')
assert initial['active']==[3] and initial['prefix_count']==4;ok('common input snapshots remain immutable')
# The search mask must not constrain an action decoded from the same retained posterior.
a=g.run_common_actions(base,{41:[0,1,2]},{41:3},config,numeric,action)
b=g.run_common_actions(copy.deepcopy(base),{41:[0,1,2]},{41:3},config,numeric,action)
assert a==b;ok('identical retained posterior gives identical common action result without mask argument')
small=copy.deepcopy(config);small['state']['expansion_budget']=1
refine=g.run_search(**dict(params,proposals={41:[]},completion_bases={41:set()},config=small))
t=refine['trace'][0];before=refine['objects'][t['before_sha256']];after=refine['objects'][t['after_sha256']]
done,_=numeric.operation_result(before,after,numeric.snapshot(before),numeric.snapshot(after),t['operation'],1,256,64);assert done==1;ok('generated frontier refinement matches original independent oracle')
tight=copy.deepcopy(small);tight['state']['max_frontier']=1;tight['state']['expansion_budget']=2
stopped=g.run_search(**dict(params,proposals={41:[]},completion_bases={41:set()},config=tight));assert stopped['charged_steps']==1 and stopped['remaining']==1 and stopped['trace'][-1]['resource_limited'];ok('capacity failure keeps unresolved parent and does not invent charged work')
seven={cid:fixture(cid,n=2) for cid in (14,17,24,25,33,37,41)};cfg=copy.deepcopy(config);cfg['state']['expansion_budget']=14
multi=g.run_search(initial=seven,catalog=[dict(component=c,live=True,prefix_count=v['prefix_count']) for c,v in seven.items()]+[dict(component=99,live=False,prefix_count=11)],scopes={c:[0,1] for c in seven},proposals={c:[0] for c in seven},completion_bases={c:{0} for c in seven},config=cfg,numeric=numeric)
assert multi['charged_steps']==14 and len(multi['states'])==7 and {t['component'] for t in multi['trace']}==set(seven);ok('all7 components compete for one original shared search budget')
assert multi['total_prefix_nodes']==sum(v['prefix_count'] for v in multi['states'].values())+11;ok('archived catalog prefixes remain charged to shared storage')
assert multi['trace'][0]['component']==14;ok('equal weighted eta breaks tie by original component order')
for c,v in multi['states'].items():numeric.snapshot(v)
ok('all7 generated final cuts independently cover original raw support')
# Incorrect fixed caps and illegal transition must fail rather than delete data.
k=g.Kernel(initial,numeric);reject('new child denied at exact prefix cap',lambda:k.child(1,0,k.value['prefix_count']))
reject('parent outside canonical supported choice rejected',lambda:k.child(1,7,256))
audit=load('separate_generated_trajectory_reader',P/'audit_generated_trace.py')
mask_reader=load('separate_integer_mask_reader',P.parent/'F0080-prior-active-search-mask-preparation-20261031/prior_active_search_mask.py')
for label,run,mask in [('baseline',base,None),('control',control,prior)]:
 value=audit.verify_search(params['initial'],params['catalog'],params['scopes'],params['proposals'],params['completion_bases'],config,numeric,trajectory,run,mask,mask_reader)
 assert value['steps']==3 and value['original_raw_operation_verifier_used'];ok(label+' complete generated trace independently verified')
for label,mutate in [('charged work',lambda r:r['trace'][0].update(charged_search_steps=2)),('component selection',lambda r:r['trace'][0].update(component=17)),('global prefix cost',lambda r:r['trace'][0].update(total_prefix_nodes=0))]:
 bad=copy.deepcopy(control);mutate(bad)
 reject(label+' tampering rejected by separate trace reader',lambda bad=bad:audit.verify_search(params['initial'],params['catalog'],params['scopes'],params['proposals'],params['completion_bases'],config,numeric,trajectory,bad,prior,mask_reader))
assert not (P/'control-once').exists();ok('real case or numerical counterfactual never executed in fixture controls')
r=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='full7_generated_search_small_fixture_original_oracle_controls_v1',passed=len(checks),checks=checks,generator=ref(P/'generated_search.py'),original_oracle_pins=ref(F/'baseline-original-oracle-pins.json'),synthetic_fixtures_only=True,real_counterfactual_or_real_baseline_generation_executed=False,conditional9D_model_GT_not_executed=True,full_source_control_entry_ready=False)
with (P/'generated-search-fixture-controls-v2.json').open('x') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(passed=len(checks),real_case_executed=False)))
