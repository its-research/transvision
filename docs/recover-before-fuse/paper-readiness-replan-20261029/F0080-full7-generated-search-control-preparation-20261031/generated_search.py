"""Independent generated search from immutable common preallocation snapshots.
No real inputs execute on import. Original frozen numerical references are
injected. A search-promotion mask never enters the common legal-action decoder.
This identity-search experiment does not reconstruct conditional9D state.
"""
import copy,json,time

class Kernel:
 def __init__(self,value,numeric,mask=None):
  self.value=copy.deepcopy(value);self.numeric=numeric;self.mask=mask;self.blocked_promotions=[];self.prefix_rows_built=0
  self.numeric.snapshot(self.value)
  assert all(self.compatible(h) for h in self.value['active'])
 def tree(self):
  v=self.value
  return self.numeric.RootTree([tuple(r) for r in v['prefixes']],[tuple(r) for r in v['slots']],[tuple((p,w) for p,w in row) for row in v['factors']],v['sequence_id'])
 def compatible(self,h):
  if self.mask is None:return True
  rows={r[0]:r for r in self.value['prefixes']};roots=[]
  while h:roots.append(rows[h][4]);h=rows[h][1]
  roots=tuple(reversed(roots));m=self.mask;part=roots[:m['prior_nodes']]
  assert m['mask_axis']=='search_promotion_only' and m['legal_action_decoder_must_not_consume_this_mask']
  return any(tuple(c[:len(part)])==part for c in m['prior_active_root_classes'])
 def child(self,h,choice,cap):
  rows={r[0]:r for r in self.value['prefixes']};existing={(r[1],r[3]):r[0] for r in rows.values() if r[0]}
  if (h,choice) in existing:return existing[h,choice]
  assert self.value['prefix_count']<cap
  tree=self.tree();assert choice in tree.allowed[h]
  parent=rows[h];choices=self.numeric.path_choices(tree,h);labels=[]
  for i,c in enumerate(choices):labels.append(i if c==-1 else labels[c])
  root=parent[2] if choice==-1 else labels[choice]
  previous=None;cursor=h
  if choice>=0:
   while cursor:
    if rows[cursor][4]==root:previous=cursor;break
    cursor=rows[cursor][1]
  jumps=[h];bit=0
  while bit<len(json.loads(rows[jumps[-1]][6])):
   jumps.append(json.loads(rows[jumps[-1]][6])[bit]);bit+=1
  new=max(rows)+1
  record=[new,h,parent[2]+1,choice,root,previous,self.numeric.canonical(jumps).decode(),self.numeric.tree_module.digest([parent[7],parent[2],choice,root])]
  self.value['prefixes'].append(record);self.value['prefix_count']+=1;self.prefix_rows_built+=1
  return new
 def promote(self,width,seed=None):
  v=self.value;tree=self.tree();active=set(v['active']);frontier=set(v['frontier'])
  if seed is not None:
   assert tree.p[seed][2]==v['nodes']
   if self.compatible(seed):active.add(seed)
   else:
    assert any(tree.ancestor(base,seed) for base in frontier),'blocked seed must remain covered'
    self.blocked_promotions.append(seed)
  terminals={h for h in frontier if tree.p[h][2]==v['nodes']}
  allowed={h for h in active|terminals if self.compatible(h)}
  self.blocked_promotions.extend(sorted((active|terminals)-allowed))
  retained=set(sorted(allowed,key=lambda h:(-tree.weights[h],tree.p[h][7]))[:width])
  for old in active-retained:
   if not any(tree.ancestor(base,old) for base in frontier):frontier.add(old)
  frontier.difference_update(retained);v['active']=sorted(retained);v['frontier']=sorted(frontier)
  self.numeric.snapshot(v)
 def execute(self,operation,config,prefix_cap,frontier_cap):
  v=self.value;base=operation['base'];width=config['state']['active_limit'];done=0;limited=False
  if base is not None:
   h=base
   while self.tree().p[h][2]<v['nodes']:
    tree=self.tree();choice=min(tree.allowed[h],key=lambda c:(-self.numeric.transition_weight(tree,h,c),c))
    h=self.child(h,choice,prefix_cap);done+=1
   self.promote(width,seed=h)
  else:
   tree=self.tree();children={(r[1],r[3]) for r in v['prefixes'] if r[0]};selected=None
   for h in sorted((h for h in v['frontier'] if tree.p[h][2]<v['nodes']),key=lambda h:(-tree.upper(h,v['nodes']),tree.p[h][7])):
    choices=tree.allowed[h];missing=sum((h,c) not in children for c in choices)
    if len(v['frontier'])-1+len(choices)>frontier_cap or v['prefix_count']+missing>prefix_cap:limited=True;continue
    selected=(h,choices);break
   if selected is not None:
    h,choices=selected;frontier=set(v['frontier']);frontier.remove(h)
    frontier.update(self.child(h,c,prefix_cap) for c in choices);v['frontier']=sorted(frontier)
    self.promote(width);done=1
  assert v['prefix_count']<=prefix_cap and len(v['frontier'])<=frontier_cap
  self.numeric.snapshot(v)
  return done,limited

def next_operation(kernel,proposals,completion_bases,remaining,total_prefix,total_frontier,config):
 v=kernel.value;tree=kernel.tree();reserve=int(not all(any(tree.ancestor(h,a) for h in v['frontier']) for a in v['active']))
 available=min(remaining,config['max_prefix_nodes']-v['prefix_count'],config['max_total_prefix_nodes']-total_prefix)
 base=None
 if len(v['frontier'])+reserve<=config['state']['max_frontier'] and total_frontier+reserve<=config['max_total_frontier']:
  base=next((h for h in proposals if 0<v['nodes']-tree.p[h][2]<=available),None)
 if base is None:return dict(base=None,kind='recoverable_prefix_refinement',requested_steps=1)
 return dict(base=base,kind='covered_frontier_completion_proposal' if base in completion_bases else 'covered_history_suffix_proposal',requested_steps=v['nodes']-tree.p[base][2],frontier_reserve=reserve)

def run_search(initial,catalog,scopes,proposals,completion_bases,config,numeric,mask=None):
 # This signature deliberately has no recorded final output, labels or GT.
 start=time.monotonic();live=sorted(initial);assert len(live)>0
 kernels={c:Kernel(initial[c],numeric,mask if mask is not None and c==mask['component'] else None) for c in live}
 proposals=copy.deepcopy(proposals);remaining=config['state']['expansion_budget'];blocked=set();trace=[];objects={}
 total_prefix=sum(v['prefix_count'] for v in catalog);total_frontier=sum(len(v['frontier']) for v in initial.values())
 assert total_prefix==sum(k.value['prefix_count'] for k in kernels.values())+sum(v['prefix_count'] for v in catalog if not v['live'])
 counts={c:len(scopes[c]) for c in live};total=sum(counts.values());assert total>0
 def put(v):
  raw=numeric.canonical(v);key=__import__('hashlib').sha256(raw).hexdigest();objects.setdefault(key,copy.deepcopy(v));return key
 while remaining:
  masses={c:numeric.mass(k.value,k.tree()) for c,k in kernels.items()}
  eligible=[c for c in live if c not in blocked and counts[c] and masses[c][-1]>0 and any(kernels[c].tree().p[h][2]<kernels[c].value['nodes'] for h in kernels[c].value['frontier'])]
  if not eligible:break
  chosen=min(eligible,key=lambda c:(-counts[c]/total*masses[c][-1],c));k=kernels[chosen];v=k.value
  operation=next_operation(k,proposals[chosen],completion_bases[chosen],remaining,total_prefix,total_frontier,config)
  before=put(v);before_prefix=v['prefix_count'];before_frontier=len(v['frontier']);before_eta=masses[chosen][-1]
  prefix_cap=min(config['max_prefix_nodes'],v['prefix_count']+config['max_total_prefix_nodes']-total_prefix)
  frontier_cap=min(config['state']['max_frontier'],len(v['frontier'])+config['max_total_frontier']-total_frontier)
  done,limited=k.execute(operation,config,prefix_cap,frontier_cap);assert 0<=done<=remaining
  if operation['base'] is not None:proposals[chosen].remove(operation['base'])
  remaining-=done;total_prefix+=v['prefix_count']-before_prefix;total_frontier+=len(v['frontier'])-before_frontier
  assert total_prefix<=config['max_total_prefix_nodes'] and total_frontier<=config['max_total_frontier']
  eta_after=numeric.mass(v,k.tree())[-1]
  trace.append(dict(component=chosen,operation=operation,charged_search_steps=done,remaining=remaining,resource_limited=limited,before_sha256=before,after_sha256=put(v),weighted_eta_before=counts[chosen]/total*before_eta,eta_after=eta_after,total_prefix_nodes=total_prefix,total_frontier=total_frontier))
  if not done:blocked.add(chosen)
 return dict(states={c:copy.deepcopy(k.value) for c,k in kernels.items()},trace=trace,objects=objects,remaining=remaining,charged_steps=config['state']['expansion_budget']-remaining,total_prefix_nodes=total_prefix,total_frontier=total_frontier,blocked_search_promotions={c:k.blocked_promotions for c,k in kernels.items()},new_prefix_rows=sum(k.prefix_rows_built for k in kernels.values()),wall_seconds=time.monotonic()-start)

def run_common_actions(search,scopes,fallbacks,config,numeric,action):
 # Mask is not a parameter and is never consulted in legal action decoding.
 kernels={c:Kernel(v,numeric) for c,v in search['states'].items()};remaining=config['state']['paper_action_budget'];reports={};prefix_total=search['total_prefix_nodes']
 for c in sorted(kernels):
  k=kernels[c];v=k.value;tree=k.tree();active,weights,_,_,eta=numeric.mass(v,tree)
  support=tuple(tuple(p for p,w in row) for row in tree.factors);slots=tree.slots
  assert v['nodes']<=config['max_decision_nodes'] and active,'this prepared case requires the original in-capacity active action branch'
  report=action.replay_search(support,slots,tuple(numeric.path_choices(tree,h) for h in active),weights,tuple(scopes[c]),remaining,config['state']['paper_action_frontier'])
  remaining-=report['action_search_steps'];assert remaining>=0
  choices=report['action'];before=v['prefix_count'];h=0
  # Same prefix cap and shared archived/live storage count apply to action output.
  cap=min(config['max_prefix_nodes'],v['prefix_count']+config['max_total_prefix_nodes']-prefix_total)
  for choice in choices:h=k.child(h,choice,cap)
  prefix_total+=v['prefix_count']-before;assert prefix_total<=config['max_total_prefix_nodes']
  numeric.snapshot(v)
  reports[c]=dict(report,output_handle=h,output_prefix_SHA=k.tree().p[h][7],action_materialization_prefixes=v['prefix_count']-before,action_materialization_steps=v['nodes'],eta_upper=eta,model_risk_bound=min(1.,eta+report['optimization_gap']),numeric_certificate=False,common_legal_action_domain=True,conditional9D_state_not_recomputed=True)
 return dict(reports=reports,states={c:k.value for c,k in kernels.items()},charged_action_search_steps=config['state']['paper_action_budget']-remaining,action_budget_remaining=remaining,total_prefix_nodes=prefix_total)
