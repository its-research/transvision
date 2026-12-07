"""Read generated raw snapshots; never import the candidate search executor.
Uses frozen independent operation_result for each unmasked primitive and a
separate integer-root mask reader for the one declared promotion intervention.
"""
import copy

def verify_search(initial,catalog,scopes,proposals,bases,config,numeric,trajectory,result,mask=None,mask_reader=None):
 states=copy.deepcopy(initial);proposals=copy.deepcopy(proposals);remaining=config['state']['expansion_budget'];blocked=set();maximum=0.;steps=0
 total_prefix=sum(v['prefix_count'] for v in catalog);total_frontier=sum(len(v['frontier']) for v in states.values());scope_total=sum(map(len,scopes.values()))
 for trace in result['trace']:
  trees={c:numeric.snapshot(v) for c,v in states.items()}
  eligible=trajectory.eligible(states,trees,scopes,blocked);assert eligible
  selected=min(eligible,key=lambda c:(-len(scopes[c])/scope_total*numeric.mass(states[c],trees[c])[-1],c));assert trace['component']==selected
  before=states[selected];tree=trees[selected];assert result['objects'][trace['before_sha256']]==before
  after=copy.deepcopy(result['objects'][trace['after_sha256']]);after_tree=numeric.snapshot(after)
  reserve=int(not all(any(tree.ancestor(h,a) for h in before['frontier']) for a in before['active']))
  budget=min(remaining,config['max_prefix_nodes']-before['prefix_count'],config['max_total_prefix_nodes']-total_prefix)
  available=[]
  if len(before['frontier'])+reserve<=config['state']['max_frontier'] and total_frontier+reserve<=config['max_total_frontier']:
   available=[h for h in proposals[selected] if 0<before['nodes']-tree.p[h][2]<=budget]
  base=available[0] if available else None
  operation=dict(base=None,kind='recoverable_prefix_refinement',requested_steps=1) if base is None else dict(base=base,kind='covered_frontier_completion_proposal' if base in bases[selected] else 'covered_history_suffix_proposal',requested_steps=before['nodes']-tree.p[base][2],frontier_reserve=reserve)
  assert trace['operation']==operation
  prefix_cap=min(config['max_prefix_nodes'],before['prefix_count']+config['max_total_prefix_nodes']-total_prefix)
  frontier_cap=min(config['state']['max_frontier'],len(before['frontier'])+config['max_total_frontier']-total_frontier)
  checked_after=after
  if mask is not None and selected==mask['component']:
   assert mask_reader is not None
   active=set(before['active']);frontier=set(before['frontier']);children={(r[1],r[3]):r[0] for r in after['prefixes'] if r[0]}
   if base is not None:
    h=base
    while after_tree.p[h][2]<before['nodes']:
     choice=min(after_tree.allowed[h],key=lambda p:(-numeric.transition_weight(after_tree,h,p),p));h=children[h,choice]
    active.add(h)
   else:
    old_children={(r[1],r[3]) for r in before['prefixes'] if r[0]}
    for h in sorted((h for h in frontier if tree.p[h][2]<before['nodes']),key=lambda h:(-tree.upper(h,before['nodes']),tree.p[h][7])):
     choices=tree.allowed[h]
     if len(frontier)-1+len(choices)>frontier_cap or before['prefix_count']+sum((h,p) not in old_children for p in choices)>prefix_cap:continue
     frontier.remove(h);frontier.update(children[h,p] for p in choices);break
   raw_active=set(active);raw_frontier=set(frontier)
   unmasked_active,unmasked_frontier=trajectory.promote(after_tree,active,frontier,before['nodes'],config['state']['active_limit'])
   checked_after=dict(after,active=sorted(unmasked_active),frontier=sorted(unmasked_frontier))
   # Raw primitive generation must still pass the unchanged original oracle.
   active,frontier=raw_active,raw_frontier
   candidates=active|{h for h in frontier if after_tree.p[h][2]==before['nodes']}
   allowed={h for h in candidates if mask_reader.compatible_search_prefix(mask,mask_reader.parent_root_path(after['prefixes'],h))}
   retained=set(sorted(allowed,key=lambda h:(-after_tree.weights[h],after_tree.p[h][7]))[:config['state']['active_limit']])
   for old in active-retained:
    if not any(after_tree.ancestor(h,old) for h in frontier):frontier.add(old)
   frontier.difference_update(retained)
   assert after['active']==sorted(retained) and after['frontier']==sorted(frontier),'promotion mask or residual retention differs from independent integer reader'
  done,limited=numeric.operation_result(before,checked_after,tree,numeric.snapshot(checked_after),operation,config['state']['active_limit'],prefix_cap,frontier_cap)
  assert done==trace['charged_search_steps'] and limited==trace['resource_limited'] and 0<=done<=remaining
  maximum=max(maximum,numeric.close(trace['weighted_eta_before'],len(scopes[selected])/scope_total*numeric.mass(before,tree)[-1]),numeric.close(trace['eta_after'],numeric.mass(after,after_tree)[-1]))
  total_prefix+=after['prefix_count']-before['prefix_count'];total_frontier+=len(after['frontier'])-len(before['frontier']);remaining-=done;steps+=done
  assert total_prefix==trace['total_prefix_nodes']<=config['max_total_prefix_nodes'] and total_frontier==trace['total_frontier']<=config['max_total_frontier'] and remaining==trace['remaining']
  states[selected]=after
  if base is not None:proposals[selected].remove(base)
  if not done:blocked.add(selected)
 assert result['states']==states and result['remaining']==remaining and result['charged_steps']==steps
 if remaining:assert not trajectory.eligible(states,{c:numeric.snapshot(v) for c,v in states.items()},scopes,blocked),'stopped with eligible original work'
 assert result['total_prefix_nodes']==total_prefix and result['total_frontier']==total_frontier
 return dict(steps=steps,unspent_budget=remaining,operations=len(result['trace']),components=len(states),max_abs_error=maximum,original_raw_operation_verifier_used=True,all_original_raw_support_cuts_independently_verified=True,independent_integer_mask_and_no_renormalization=mask is not None,ATOL=numeric.ATOL,RTOL=numeric.RTOL)
