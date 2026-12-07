"""Integer provenance mask for search promotion only, never legal-action support.
Inputs are previous active classes plus the common preallocation snapshot. No
current selected output, posterior, feature, target, weight or GT enters the mask.
"""
def parent_root_path(prefixes,handle):
 rows={r[0]:r for r in prefixes};path=[];seen=set()
 while handle:
  assert type(handle) is int and handle not in seen and handle in rows
  seen.add(handle);r=rows[handle]
  assert len(r)==8 and type(r[1]) is int and 0<=r[1]<handle and type(r[2]) is int
  assert type(r[3]) is int and -1<=r[3]<r[2]-1
  path.append(r);handle=r[1]
 path.reverse();roots=[]
 for i,r in enumerate(path):
  assert r[2]==i+1
  root=i if r[3]==-1 else roots[r[3]]
  assert type(r[4]) is int and r[4]==root
  roots.append(root)
 return tuple(roots)

def make_mask(previous_component,initial_snapshot,previous_members,current_members):
 assert previous_component['component']==41 and previous_component['nodes']>0
 old_n=previous_component['nodes']
 assert len(previous_members)==old_n and len(current_members)==initial_snapshot['nodes']
 assert previous_members==current_members[:old_n] and len(set(current_members))==len(current_members)
 assert initial_snapshot['nodes']>=old_n
 prefixes=initial_snapshot['prefixes'];rows={r[0]:r for r in prefixes}
 active=previous_component['active'];assert active and len({r['handle'] for r in active})==len(active)
 paths=[]
 for record in active:
  handle=record['handle'];assert handle in rows and rows[handle][7]==record['sha256']
  roots=parent_root_path(prefixes,handle);assert len(roots)==old_n
  paths.append(roots)
 assert len(set(paths))==len(paths)
 return dict(component=41,prior_nodes=old_n,prior_active_root_classes=[list(p) for p in sorted(paths)],source_active_handles=sorted(r['handle'] for r in active),mask_axis='search_promotion_only',raw_factor_support_and_residual_probability_unchanged=True,common_all_supported_legal_action_domain_unchanged=True,legal_action_decoder_must_not_consume_this_mask=True)

def compatible_search_prefix(mask,roots):
 assert mask['mask_axis']=='search_promotion_only'
 assert mask['legal_action_decoder_must_not_consume_this_mask'] is True
 assert type(roots) is tuple and all(type(v) is int and 0<=v<=i for i,v in enumerate(roots))
 old_n=mask['prior_nodes'];part=roots[:old_n]
 return any(tuple(c[:len(part)])==part for c in mask['prior_active_root_classes'])
