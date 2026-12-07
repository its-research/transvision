"""Independent strict prefix-minus-classes coverage, mass and recovery provenance.

No production imports. Structural cut closure proves coverage of the declared
fixed raw-factor support; it does not enumerate a real cohort's full posterior.
Decimal subtraction checks the documented padded float64 arithmetic using
independently checked gross/retained inputs, not a formal interval proof.
"""
from pathlib import Path
from decimal import Decimal,localcontext
import hashlib,importlib.util,json,math,sqlite3,time
from collections import defaultdict
ROOT=Path('/Volumes/Data/test/recover-before-fuse')
TREE_PATH=ROOT/'source-freezes/rbf-independent-identity-forest-audit-v1-20261001/oracle.py'
TREE_SHA='24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
ATOL=RTOL=1e-8
EPS=2.220446049250313e-16

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(v):return hashlib.sha256(canonical(v)).hexdigest()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert sha(TREE_PATH)==TREE_SHA
_spec=importlib.util.spec_from_file_location('frozen_independent_root_structure',TREE_PATH)
_structure=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_structure)
IndependentRootTree=_structure.IndependentRootTree
lse=_structure.lse

def close(got,expected):
 assert math.isfinite(got) and math.isfinite(expected)
 error=abs(got-expected)
 assert error<=ATOL+RTOL*abs(expected),('independent arithmetic mismatch',got,expected)
 return error

def path_choices(tree,h):
 choices=[]
 while h:choices.append(tree.p[h][3]);h=tree.p[h][1]
 return tuple(reversed(choices))
def roots(choices):
 values=[]
 for i,p in enumerate(choices):
  assert type(p) is int and -1<=p<i
  values.append(i if p==-1 else values[p])
 return tuple(values)
def ancestor_at_depth(tree,h,depth):
 assert 0<=depth<=tree.p[h][2]
 distance=tree.p[h][2]-depth
 while distance:
  bit=distance.bit_length()-1;h=json.loads(tree.p[h][6])[bit];distance-=1<<bit
 return h

def regions(tree,summary,width):
 n=summary['nodes'];active=[r['handle'] for r in summary['active']];frontier=[r['handle'] for r in summary['frontier']]
 assert summary['representation']=='exclusive_root_partition_regions_v1'
 assert len(active)<=width
 covered,_=tree.cut(active,frontier,n)
 maximum=0.;references=0
 for r in summary['active']:
  h=r['handle'];assert r['sha256']==tree.p[h][7];maximum=max(maximum,close(r['log_weight'],tree.weights[h]))
 for r in summary['frontier']:
  h=r['handle'];assert r['sha256']==tree.p[h][7] and r['depth']==tree.p[h][2]
  assert r['nodes']==n and r['factor_revision']==0
  assert r['region_recipe']=='prefix_region_minus_retained_terminal_classes_v1'
  assert r['region_sha256']==digest({k:v for k,v in r.items() if k!='region_sha256'})
  expected={leaf for leaf in active if tree.ancestor(h,leaf)}
  found={x['handle'] for x in r['excluded_leaves']}
  assert len(found)==len(r['excluded_leaves']) and found==expected,'wrong strict residual exclusion set'
  references+=len(found)
  for leaf in r['excluded_leaves']:
   assert leaf['sha256']==tree.p[leaf['handle']][7]
   maximum=max(maximum,close(leaf['log_weight'],tree.weights[leaf['handle']]))
  maximum=max(maximum,close(r['log_gross_upper'],tree.upper(h,n)))
  if not found:
   assert r['log_excluded_mass'] is None and r['gross_padding']==r['excluded_lower_padding']==r['output_padding']==0.
   maximum=max(maximum,close(r['log_upper'],r['log_gross_upper']))
  else:
   # Compare with a different precision/algorithm than the producer's expm1.
   known=lse(x['log_weight'] for x in r['excluded_leaves']);maximum=max(maximum,close(r['log_excluded_mass'],known))
   padding=64*EPS*max(1.,abs(r['log_gross_upper']),abs(known),n,len(found))
   assert r['gross_padding']==r['excluded_lower_padding']==padding
   gross=math.nextafter(r['log_gross_upper']+padding,math.inf)
   lower=math.nextafter(known-padding,-math.inf);assert gross>lower
   with localcontext() as context:
    context.prec=90
    g=Decimal.from_float(gross)
    residual=g+(Decimal(1)-(Decimal.from_float(lower)-g).exp()).ln()
    expected=float(residual)+r['output_padding']
   value_without_output_pad=float(residual)
   max_pad_error=abs(r['output_padding']-32*EPS*max(1.,abs(value_without_output_pad),len(found)))
   assert max_pad_error<=1e-24
   maximum=max(maximum,close(r['log_upper'],expected))
 assert references==len(covered)==summary['residual_exclusion_references']<=width
 assert summary['residual_region_metadata_bytes']==len(canonical(summary['frontier']))
 weights=[tree.weights[h] for h in active]
 retained=lse(weights) if weights else None
 terms=[r['log_upper'] for r in summary['frontier']]+[r['log_weight'] for r in summary['active']]
 raw=lse(terms);upper=raw+32*EPS*max(1.,abs(max(terms)),abs(raw),len(terms))
 eta=0. if not frontier else 1. if not active else max(0.,min(1.,-math.expm1(min(0.,retained-upper))))
 if active:maximum=max(maximum,close(summary['log_retained'],retained))
 else:assert summary['log_retained'] is None
 maximum=max(maximum,close(summary['log_partition_upper'],upper),close(summary['eta_upper'],eta))
 assert tree.p[summary['output_handle']][2]==n and tree.p[summary['output_handle']][7]==summary['output_sha256']
 for r in summary['branches']:assert tree.p[r['handle']][2]==n and tree.p[r['handle']][7]==r['sha256']
 return dict(retained=retained,upper=upper,eta=eta,weight=summary['weight'],references=references,max_abs_error=maximum,active=bool(active))

def verify_recovery(tree,current,previous_tree,previous,current_members,previous_members,rec,previous_decision,discovered):
 chosen=current['output_handle'];old_n=previous['nodes'];previous_members=previous_members[:old_n]
 same=current['component']==previous['component']
 if same:
  h=ancestor_at_depth(tree,chosen,old_n);projection_choices=path_choices(previous_tree,h)
  expected_sha=previous_tree.p[h][7];declared_handle=h
 else:
  local={g:i for i,g in enumerate(current_members[:current['nodes']])};old_local={g:i for i,g in enumerate(previous_members)};projection_choices=[]
  for global_i in previous_members:
   prefix=tree.p[ancestor_at_depth(tree,chosen,local[global_i]+1)];choice=prefix[3]
   assert choice==-1 or current_members[choice] in old_local, 'old identity factor crosses archived predecessor components'
   projection_choices.append(-1 if choice==-1 else old_local[current_members[choice]])
  projection_choices=tuple(projection_choices);expected_sha=digest(['root_partition_predecessor_projection_v1',previous['component'],list(projection_choices)])
  declared_handle=0
  for choice in projection_choices:
   found=[h for h in previous_tree.children[declared_handle] if previous_tree.p[h][3]==choice]
   assert len(found)<=1
   if not found:declared_handle=None;break
   declared_handle=found[0]
 projected_roots=roots(projection_choices)
 # Extensional comparison prevents alternative parent encodings of the same
 # identity class from being falsely labelled as an absent predecessor.
 excluded_roots={roots(path_choices(previous_tree,r['handle'])) for r in previous['active']}
 old_output_roots=roots(path_choices(previous_tree,previous['output_handle']))
 absent=projected_roots not in excluded_roots and projected_roots!=old_output_roots
 if not absent:
  assert rec is None,'claimed recovery is the same identity class as a previous retained/output class'
  return None
 assert rec is not None,'actual output-class recovery was omitted from audit'
 assert rec['previous_component']==previous['component'] and rec['current_component']==current['component'] and rec['output_handle']==chosen
 assert rec['projection_nodes']==old_n and rec['projection_recipe']=='restrict_current_class_to_predecessor_member_map'
 assert rec['scope']=='actual_output_class_outside_previous_active_and_output'
 assert rec['predecessor_handle']==declared_handle and rec['projection_sha256']==expected_sha
 slots=set()
 for i,root in enumerate(projected_roots):
  assert projection_choices[i] in dict(previous_tree.factors[i])
  slot=(root,*previous_tree.slots[i]);assert slot not in slots;slots.add(slot)
 covering=[]
 for region in previous['frontier']:
  prefix=roots(path_choices(previous_tree,region['handle']))
  exclusions={roots(path_choices(previous_tree,e['handle'])) for e in region['excluded_leaves']}
  if projected_roots[:len(prefix)]==prefix and projected_roots not in exclusions:covering.append(region['region_sha256'])
 assert len(covering)==1,'recovered predecessor must be inside exactly one old residual region'
 known=declared_handle is not None and declared_handle in discovered and discovered[declared_handle]<=previous_decision
 assert rec['previously_discovered']==known and rec['previously_unexpanded']==(not known)
 return dict(previous_component=previous['component'],current_component=current['component'],output_handle=chosen,predecessor_handle=declared_handle,prior_residual_region_sha256=covering[0],previously_discovered=known,merge_projection=not same,expired_output_only=current['expired_output_only'],scope='actual model output class; physical correctness and emitted state checked separately')

def audit_database(path,expected_sha,progress=lambda v:None):
 path=Path(path);assert sha(path)==expected_sha;start=time.monotonic();db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
 try:
  assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};configuration=meta['config'];state=configuration['state'];limits=configuration
  assert meta['schema'] in {'persistent_exclusive_completion_component_identity_v1','persistent_exclusive_completion_allocation_teacher_v1','persistent_exclusive_completion_learned_allocation_v1','persistent_exclusive_completion_teacher_raw_probe_witness_v1','persistent_exclusive_completion_teacher_shared_probe_witness_v2'}
  assert configuration['residual_partition_version']==1 and state['candidate_protocol']=='rbf-all-class-top64-v1'
  assert meta['state']['revision']==0,'mutable factor revision requires independently versioned raw factor history'
  members={c:[g for g, in db.execute('SELECT global_i FROM component_members WHERE component=? ORDER BY local_i',(c,))] for c, in db.execute('SELECT component FROM component_catalog')}
  live={c for c, in db.execute('SELECT component FROM component_catalog WHERE live=1')};owners=dict(db.execute('SELECT global_i,component FROM component_owners'))
  count=db.execute('SELECT count(*) FROM observations').fetchone()[0]
  assert set(owners)==set(range(count)) and set(owners.values())<=live and sorted(g for c in live for g in members[c])==list(range(count))
  for i,p in db.execute('SELECT i,p FROM potentials WHERE p>=0'):assert p<i and owners[i]==owners[p]
  trees={};discovered={};prefix_count=0;maximum=0.
  for c in members:
   km={k:json.loads(v) for k,v in db.execute(f'SELECT k,v FROM pc{c}_meta')};assert km['residual_partition_version']==1
   slots=list(db.execute(f'SELECT source,frame FROM pc{c}_observations ORDER BY i'));factors=[[] for x in slots]
   for i,p,w in db.execute(f'SELECT i,p,w FROM pc{c}_potentials ORDER BY i,p'):factors[i].append((p,w))
   assert all(row and row[0][0]==-1 and len(row)==len(dict(row)) for row in factors)
   tree=IndependentRootTree(db.execute(f'SELECT * FROM pc{c}_prefixes').fetchall(),slots,factors,meta['sequence_id']);assert set(tree.p)==set(range(len(tree.p)));trees[c]=tree;prefix_count+=len(tree.p)
   discovered[c]=dict(db.execute(f'SELECT h,decision_us FROM pc{c}_discovered'))
   for h,rev,value in db.execute(f'SELECT h,revision,value FROM pc{c}_weights'):assert rev==0;maximum=max(maximum,close(value,tree.weights[h]))
  assert prefix_count<=limits['max_total_prefix_nodes'] and sum(map(len,members.values()))<=limits['max_member_rows']
  previous_n=0;previous_prediction=previous_audit='0'*64;last={};latest_prefix={};checks=refs=events=0;recoveries=[];last_clock=-1
  for ordinal,event_id,pb,ab in db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal'):
   p,a=json.loads(pb),json.loads(ab);assert ordinal==events and event_id==a['event_id'] and a['sequence_id']==meta['sequence_id']
   assert a['configuration_sha256']==digest(configuration) and p['previous_commit_sha256']==previous_prediction and a['previous_audit_sha256']==previous_audit
   assert digest({k:v for k,v in p.items() if k!='commit_sha256'})==p['commit_sha256']==a['prediction_sha256']
   previous_prediction,previous_audit=p['commit_sha256'],digest(a)
   clock=p['decision_timestamp_us'];assert clock>=last_clock;last_clock=clock
   n=a['observation_count'];assert n==previous_n+a['new_observations'] and not a['rescored_rows']
   assert a['explicit_residual_partition'] is True and a['residual_partition_version']==1 and a['formal_numeric_certificate'] is False and a['true_posterior_or_metric_bound'] is False
   assert a['search_steps']<=state['expansion_budget'] and a['action_search_steps']<=state['paper_action_budget'] and a['state_updates']<=state['max_replay_operations']
   admitted=[];values=[];seen=set()
   for s in a['components']:
    c=s['component'];assert c not in seen;seen.add(c);tree=trees[c];admitted.extend(members[c][:s['nodes']]);assert s['nodes']<=len(members[c])
    handles=[s['output_handle'],s['fallback_handle']]+[r['handle'] for r in s['active']]+[r['handle'] for r in s['frontier']]
    assert all(h<s['prefix_nodes'] for h in handles) and latest_prefix.get(c,0)<=s['prefix_nodes']<=len(tree.p)
    latest_prefix[c]=s['prefix_nodes'];v=regions(tree,s,state['active_limit']);values.append(v);refs+=v['references'];maximum=max(maximum,v['max_abs_error']);checks+=1
    claimed={rec['previous_component']:rec for rec in s['recovery_events']};assert len(claimed)==len(s['recovery_events'])
    predecessors=s['predecessors'] if s['merge_restart'] else [c] if c in last else []
    assert set(claimed)<=set(predecessors)
    for previous in predecessors:
     assert previous in last,'missing archived predecessor snapshot'
     old,old_clock=last[previous]
     checked=verify_recovery(tree,s,trees[previous],old,members[c],members[previous],claimed.get(previous),old_clock,discovered[previous])
     if checked is not None:recoveries.append(dict(event_ordinal=ordinal,decision_us=clock,**checked))
   assert sorted(admitted)==list(range(n)) and len(seen)<=limits['max_components']
   assert a['total_frontier']==sum(len(s['frontier']) for s in a['components'])<=limits['max_total_frontier']
   assert a['total_prefix_nodes']==sum(latest_prefix.values())<=limits['max_total_prefix_nodes']
   assert a['residual_exclusion_references']==sum(v['references'] for v in values)
   assert a['residual_region_metadata_bytes']==sum(s['residual_region_metadata_bytes'] for s in a['components'])
   maximum=max(maximum,close(a['log_partition_upper'],math.fsum(v['upper'] for v in values)),close(a['weighted_truncation_risk_upper'],math.fsum(v['weight']*v['eta'] for v in values)))
   ratio=math.fsum(v['retained']-v['upper'] for v in values) if all(v['active'] for v in values) else None
   omitted=1. if ratio is None else max(0.,min(1.,-math.expm1(min(0.,ratio))))
   maximum=max(maximum,close(a['product_omitted_mass_upper'],omitted))
   for s in a['components']:last[s['component']]=(s,clock)
   previous_n=n;events+=1
   if events%25==0:progress(dict(completed_events=events,total_events=meta['state']['events'],ETA_seconds=None,ETA_reason='remaining prefix closure/projection complexity varies'))
  assert previous_n==count and events==meta['state']['events']
  assert previous_prediction==meta['state']['prediction_sha256'] and previous_audit==meta['state']['audit_sha256']
  assert all(latest_prefix[c]==len(trees[c].p) for c in members)
  assert sha(path)==expected_sha
  return dict(kind='rbf_independent_exclusive_forest_structure_mass_recovery_scope_v1',database_sha256=expected_sha,sequence_id=meta['sequence_id'],events=events,components=len(members),prefixes=prefix_count,component_event_snapshots=checks,strict_explicit_residual_partition_pass=True,declared_fixed_support_coverage_pass=True,all_padded_mass_arithmetic_independently_verified=True,retained_exclusion_references=refs,output_class_recoveries_verified=len(recoveries),recoveries=recoveries,max_abs_arithmetic_error=maximum,atol=ATOL,rtol=RTOL,formal_interval_certificate=False,true_posterior_guarantee=False,fresh_branch_state_numeric_replay_admitted=False,all_203_features_independently_accepted=False,physical_recovery_correctness_or_metrics_admitted=False,complete_online_method_accepted=False,paper_performance_complete=False,elapsed_seconds=time.monotonic()-start)
 finally:db.close()
