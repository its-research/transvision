"""Independent finite parent-history oracle, not a tracker or performance result.

Inputs explicitly declare source IDs, frame keys, causal arrival order, strictly earlier parent choices and
finite log potentials. No production enumerator, legality, bounds or decoder is
imported. Root identity loss is normalized Hamming over a declared node subset.
"""
import itertools,math,json,argparse,decimal
from fractions import Fraction
from pathlib import Path
from collections import defaultdict

def oracle(nodes,loss_nodes=None,max_configurations=100000):
 if not isinstance(nodes,list):raise ValueError('nodes must be a list')
 ids=[n['node_id'] for n in nodes]
 if len(set(ids))!=len(ids) or any(not isinstance(v,str) or not v for v in ids):raise ValueError('unique nonempty node IDs required')
 positions={v:i for i,v in enumerate(ids)};choice_lists=[]
 for index,node in enumerate(nodes):
  if type(node['source_id']) is not int or node['source_id'] not in {-1,0,1} or not isinstance(node['frame_id'],str) or not node['frame_id']:raise ValueError('explicit source/frame identity required')
  if type(node['information_us']) is not int or type(node['arrival_us']) is not int or node['information_us']<0 or node['arrival_us']<node['information_us']:raise ValueError('causal node times required')
  if index and nodes[index-1]['arrival_us']>node['arrival_us']:raise ValueError('nondecreasing arrival order required')
  choices=node['choices'];parents=[c['parent_id'] for c in choices]
  if not choices or len(set(parents))!=len(parents) or None not in parents:raise ValueError('unique choices with birth required')
  if node['source_id']==-1 and parents!=[None]:raise ValueError('carry anchor permits birth only')
  for c in choices:
   parent=c['parent_id'];weight=c['log_potential']
   if parent is not None and (parent not in positions or positions[parent]>=index):raise ValueError('parent must be strictly earlier in node order')
   if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or abs(weight)>1000:raise ValueError('finite log potential in [-1000,1000] required')
  choice_lists.append(choices)
 configurations=math.prod(map(len,choice_lists))
 if type(max_configurations) is not int or max_configurations<1 or configurations>max_configurations:raise ValueError('reference enumeration limit exceeded')
 loss_nodes=ids if loss_nodes is None else loss_nodes
 if len(set(loss_nodes))!=len(loss_nodes) or any(v not in positions for v in loss_nodes):raise ValueError('loss node subset differs')
 loss_indices=[positions[v] for v in loss_nodes];histories=[]
 with decimal.localcontext() as context:
  context.prec=80
  for chosen in itertools.product(*choice_lists):
   roots=[];occupied=set();valid=True
   for index,c in enumerate(chosen):
    root=ids[index] if c['parent_id'] is None else roots[positions[c['parent_id']]]
    slot=(root,nodes[index]['source_id'],nodes[index]['frame_id'])
    if nodes[index]['source_id']!=-1:
     if slot in occupied:valid=False;break
     occupied.add(slot)
    roots.append(root)
   if not valid:continue
   log_weight=sum((Fraction.from_float(float(c['log_potential'])) for c in chosen),Fraction())
   histories.append({'parents':tuple(c['parent_id'] for c in chosen),'roots':tuple(roots),'loss_action':tuple(roots[i] for i in loss_indices),'log_weight_fraction':log_weight})
  if not histories:raise ValueError('no legal identity histories')
  offset=max(h['log_weight_fraction'] for h in histories)
  for h in histories:
   gap=h['log_weight_fraction']-offset;h['weight']=(decimal.Decimal(gap.numerator)/decimal.Decimal(gap.denominator)).exp()
   if h['weight']<=0:raise ValueError('Decimal reference numeric domain exhausted; no zero-mass substitution permitted')
  offset_decimal=decimal.Decimal(offset.numerator)/decimal.Decimal(offset.denominator)
  total=sum((h['weight'] for h in histories),decimal.Decimal(0));action_mass=defaultdict(decimal.Decimal)
  for h in histories:action_mass[h['loss_action']]+=h['weight']/total
  actions=sorted(action_mass);risks={}
  for action in actions:
   risk=sum((mass*decimal.Decimal(sum(a!=b for a,b in zip(action,truth)))/decimal.Decimal(max(1,len(loss_indices))) for truth,mass in action_mass.items()),decimal.Decimal(0));risks[action]=risk
  best=min(actions,key=lambda a:(risks[a],a))
  return {'kind':'independent_finite_parent_history_oracle_v1','enumeration_domain':'Cartesian product of explicit strictly-earlier parent choices; reject repeated (root, source_id, frame_id) slot','loss':'normalized root identity Hamming on declared loss_nodes','loss_nodes':loss_nodes,'legal_histories':len(histories),'cartesian_configurations':configurations,'log_partition_decimal':str(offset_decimal+total.ln()),'history_probabilities':[{'parents':h['parents'],'roots':h['roots'],'probability_decimal':str(h['weight']/total)} for h in histories],'legal_action_posteriors':[{'action':a,'probability_decimal':str(action_mass[a]),'risk_decimal':str(risks[a])} for a in actions],'bayes_action':best,'bayes_risk_decimal':str(risks[best]),'decimal_precision':80,'production_modules_imported':False,'performance_claim':False}

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args();x=json.loads(Path(a.input).read_text());r=oracle(x['nodes'],x.get('loss_nodes'),x.get('max_configurations',100000))
 with Path(a.output).open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
if __name__=='__main__':main()
