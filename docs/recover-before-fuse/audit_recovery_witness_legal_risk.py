"""Independent full-support enumeration for the frozen five-node synthetic witness."""
import argparse,decimal,hashlib,itertools,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args()
path=pathlib.Path(a.input);data=path.read_bytes();w=json.loads(data)
D=decimal.Decimal;decimal.getcontext().prec=80
rows=w['old_rows_before'][1]+[[[-1,-30.0],[0,0.0]],[[-1,-30.0],[2,0.0]]]
slots=[(0,'initial'),(0,'initial'),(1,'initial'),(0,'later'),(0,'later')]
legal={}
for choice in itertools.product(*rows):
 roots=[];used=set()
 for i,(parent,weight) in enumerate(choice):
  root=i if parent<0 else roots[parent];slot=(root,*slots[i])
  if slot in used:break
  used.add(slot);roots.append(root)
 else:legal[tuple(x[0] for x in choice)]=(tuple(roots),sum((D.from_float(float(x[1])) for x in choice),D(0)).exp())
z=sum((v[1] for v in legal.values()),D(0))
def risk(h,scope):
 r=legal[h][0]
 return sum((mass*D(sum(r[i]!=roots[i] for i in scope))/D(len(scope)) for roots,mass in legal.values()),D(0))/z
reports=[]
for t in w['trace']:
 scope=sorted({i for c in t['audits'][1]['components'] for i in c['decision_indices']})
 # The witness is one component with original global ordering.
 assert len(t['audits'][1]['components'])==1
 best=min(risk(h,scope) for h in legal)
 item={'iteration':t['iteration'],'decision_indices':scope,'minimum_legal_model_risk':str(best)}
 for name in ['beam_action','recoverable_action']:
  h=tuple(t[name]);assert h in legal
  value=risk(h,scope);item[name]={'legal':True,'risk':str(value),'regret':str(value-best)}
 reports.append(item)
out={'scope':'Exact enumeration with Decimal80 numerical arithmetic; synthetic model risk, not physical identity error or full F acceptance','input_sha256':hashlib.sha256(data).hexdigest(),'auditor_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'rows':rows,'source_frame_slots':slots,'legal_parent_histories':len(legal),'partition':str(z),'events':reports}
with pathlib.Path(a.output).open('x') as f:json.dump(out,f,indent=2)
print(json.dumps({'legal_histories':len(legal),'final':reports[-1]}))
