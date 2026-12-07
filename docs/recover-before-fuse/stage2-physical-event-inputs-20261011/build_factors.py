"""Freeze synthetic causal motion factors without evaluator identity access."""
from pathlib import Path
from decimal import Decimal, localcontext
import json,hashlib,datetime
R=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
model={'kind':'synthetic_past_observation_motion_potential_v1','birth_log_potential':-3.0,'xy_variance':0.4,'candidate_rule':'latest strictly earlier observed frame per source plus earlier-index different-source observations in current frame; no identity labels, distance truncation, or future rows','normalization':'per-row log-softmax','learned_checkpoint':False,'real_tracking_model_qualification':False}
results=[]
for case in ('physical_path_crossing','geometric_occlusion_reappearance'):
 p=R/(case+'-input.json');d=json.loads(p.read_text());obs=d['observations'];rows=[]
 with localcontext() as ctx:
  ctx.prec=80
  for i,current in enumerate(obs):
   latest={}
   for previous in obs[:i]:
    if previous['information_us']<current['information_us']:
     s=previous['source_id'];latest[s]=max(latest.get(s,-1),previous['information_us'])
   choices=[(-1,Decimal(str(model['birth_log_potential'])))];witness=[]
   for j,previous in enumerate(obs[:i]):
    allow=(previous['information_us']==latest.get(previous['source_id'])) or (previous['information_us']==current['information_us'] and previous['source_id']!=current['source_id'])
    if not allow:continue
    assert previous['arrival_us']<=current['arrival_us']
    dt=Decimal(current['state_us']-previous['state_us'])/Decimal(1000000)
    delta=[Decimal(str(current['mean'][k]))-Decimal(str(previous['mean'][k]))-dt*Decimal(str(previous['mean'][7+k])) for k in range(2)]
    score=-sum(x*x for x in delta)/(2*Decimal(str(model['xy_variance'])))
    choices.append((j,score));witness.append({'parent_index':j,'delta_xy_decimal':[str(x) for x in delta],'unnormalized_log_potential_decimal':str(score)})
   norm=sum(score.exp() for _,score in choices).ln()
   rows.append({'node_index':i,'choices':[[j,float(score-norm)] for j,score in choices],'log_normalizer_decimal':str(norm),'motion_witness':witness})
 out={'kind':'synthetic_full_causal_motion_factor_rows_v1','input_sha256':sha(p),'model':model,'rows':rows,'evaluator_identity_read':False,'online_neural_checkpoint_applied':False,'tracker_replay_accepted':False}
 q=R/(case+'-factors.json');q.write_text(json.dumps(out,sort_keys=True,separators=(',',':')));results.append({'case':case,'rows':len(rows),'input_sha256':sha(p),'factor_sha256':sha(q),'maximum_choices':max(len(x['choices']) for x in rows)})
(R/'factor-freeze.json').write_text(json.dumps({'prepared_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'builder_sha256':sha(Path(__file__)),'model':model,'cases':results,'independent_factor_verification_pending':True,'full_F_acceptance':False},indent=2));print(json.dumps(results,indent=2))
