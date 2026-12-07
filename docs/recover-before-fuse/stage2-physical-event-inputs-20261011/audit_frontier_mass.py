"""Independent factor sums, disjoint prefix cover, retained/upper mass and eta."""
from pathlib import Path
import json,sqlite3,math,hashlib,datetime
R=Path(__file__).resolve().parent/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
def lse(xs):
 xs=list(xs)
 if not xs:return -math.inf
 m=max(xs);return m+math.log(math.fsum(math.exp(x-m) for x in xs))
reports=[]
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 folder=R/case;db=sqlite3.connect((folder/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True);observations=json.loads((folder/'input.json').read_bytes())['observations'];factors=json.loads((folder/'factors.json').read_bytes())['rows'];checked=0;max_weight_error=max_upper_error=max_eta_error=0.;eta=[];cover_nodes=0
 for t in range(0,2000001,100000):
  a=json.loads((folder/(str(t)+'-audit.json')).read_bytes())
  for c in a['components']:
   cid=c['component'];mapping=dict(db.execute('SELECT local_i,global_i FROM component_members WHERE component=?',(cid,)));n=c['nodes']
   prefixes={h:(parent,depth,choice,root) for h,parent,depth,choice,root in db.execute(f'SELECT h,parent,depth,choice,root FROM pc{cid}_prefixes')};memo={0:0.};chainmemo={0:[]}
   def chain(h):
    if h not in chainmemo:
     parent,depth,choice,root=prefixes[h];chainmemo[h]=chain(parent)+[(depth-1,choice,root)]
    return chainmemo[h]
   def weight(h):
    if h not in memo:
     parent,depth,choice,root=prefixes[h];global_i=mapping[depth-1];global_p=-1 if choice<0 else mapping[choice]
     parent_roots=[r for _,_,r in chain(parent)]
     row=factors[global_i]['choices'];transition=dict(row)[-1] if choice<0 else lse(w for gp,w in row if gp>=0 and parent_roots[next(i for i,g in mapping.items() if g==gp)]==root)
     memo[h]=math.fsum([weight(parent),transition])
    return memo[h]
   handles={v['handle'] for v in c['active']+c['frontier']};frontier_handles={v['handle'] for v in c['frontier']};assert len(handles)==len(c['active'])+len(c['frontier'])
   for h in handles:
    cursor=prefixes[h][0]
    while cursor is not None:assert not (h in frontier_handles and cursor in frontier_handles);cursor=prefixes[cursor][0]
    slots=set();roots=[]
    for i,parent,root in chain(h):
     o=observations[mapping[i]];assert parent==-1 or 0<=parent<i
     expected=i if parent==-1 else roots[parent];assert root==expected;roots.append(root)
     slot=(o['source_id'],o['frame_id'],root);assert slot not in slots;slots.add(slot)
   children={}
   for child,(parent,depth,choice,root) in prefixes.items():
    if parent is not None and depth<=n:children.setdefault(parent,[]).append(child)
   active_handles={v['handle'] for v in c['active']};queue=[0];visited=set()
   while queue:
    h=queue.pop();assert h not in visited;visited.add(h);cover_nodes+=1
    parent,depth,choice,root=prefixes[h]
    if h in frontier_handles:continue
    if depth==n:assert h in active_handles;continue
    assert depth<n
    history=chain(h);prior_roots=[r for _,_,r in history];o=observations[mapping[depth]]
    forbidden={r for i,_,r in history if (observations[mapping[i]]['source_id'],observations[mapping[i]]['frame_id'])==(o['source_id'],o['frame_id'])}
    groups={}
    for gp,w in sorted(factors[mapping[depth]]['choices']):
     local_p=-1 if gp<0 else next(i for i,g in mapping.items() if g==gp)
     if local_p>=0:
      assert local_p<depth
      target=prior_roots[local_p]
      if target in forbidden:continue
     else:target=-1
     groups.setdefault(target,local_p)
    actual=children.get(h,[]);assert len(actual)==len(groups)
    assert sorted(prefixes[x][2] for x in actual)==sorted(groups.values())
    queue.extend(actual)
   retained=lse(weight(v['handle']) for v in c['active']);uppers=[]
   row_logs=[lse(value for _,value in factors[mapping[i]]['choices']) for i in range(n)]
   for v in c['active']:
    assert prefixes[v['handle']][1]==n;error=abs(weight(v['handle'])-v['log_weight']);assert error<=1e-4;max_weight_error=max(max_weight_error,error)
   for v in c['frontier']:
    depth=prefixes[v['handle']][1];assert v['depth']==depth<=n
    raw=weight(v['handle'])+math.fsum(row_logs[depth:]);error=abs(raw-v['log_gross_upper']);assert error<=1e-4
    max_upper_error=max(max_upper_error,error)
    leaves=[]
    for leaf in c['active']:
     h=leaf['handle']
     while prefixes[h][1]>depth:h=prefixes[h][0]
     if h==v['handle']:leaves.append(leaf['handle'])
    assert sorted(leaves)==sorted(x['handle'] for x in v['excluded_leaves'])
    for leaf in v['excluded_leaves']:assert abs(weight(leaf['handle'])-leaf['log_weight'])<=1e-4
    gross=v['log_gross_upper'];assert abs(raw-gross)<=1e-4
    if leaves:
     known=lse(weight(h) for h in leaves);pad=64*2.220446049250313e-16*max(1.,abs(gross),abs(known),n,len(leaves))
     assert v['gross_padding']==v['excluded_lower_padding']==pad
     padded=math.nextafter(gross+pad,math.inf);lower=math.nextafter(known-pad,-math.inf);residual=padded+math.log(-math.expm1(lower-padded));output_pad=32*2.220446049250313e-16*max(1.,abs(residual),len(leaves));expected=math.nextafter(residual+output_pad,math.inf)
     assert abs(expected-v['log_upper'])<=1e-4
    else:assert v['log_upper']==gross
    body={k:z for k,z in v.items() if k!='region_sha256'};assert hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==v['region_sha256']
    uppers.append(v['log_upper']);checked+=1
   upper=lse([retained]+uppers);expected_eta=0. if not uppers else 1. if not c['active'] else -math.expm1(min(0.,retained-upper))
   if c['active']:assert abs(retained-c['log_retained'])<=1e-4
   assert abs(upper-c['log_partition_upper'])<=1e-4
   error=abs(expected_eta-c['eta_upper']);assert error<=1e-4;max_eta_error=max(max_eta_error,error);eta.append(c['eta_upper'])
 reports.append({'case':case,'all_events':21,'frontier_prefixes_checked':checked,'complete_cover_tree_nodes_checked':cover_nodes,'maximum_active_weight_error':max_weight_error,'maximum_frontier_upper_error':max_upper_error,'maximum_eta_error':max_eta_error,'minimum_eta':min(eta),'maximum_eta':max(eta)});db.close()
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'all42_event_legal_disjoint_prefixes_and_mass_arithmetic_verified':True,'atol':1e-4,'formal_interval_certificate':False,'full_support_coverage_proven':True,'global_exact_partition_proven':False,'independent_recovery_witness_complete':False,'full_F_acceptance':False}
(R/'independent-frontier-mass-admission.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
