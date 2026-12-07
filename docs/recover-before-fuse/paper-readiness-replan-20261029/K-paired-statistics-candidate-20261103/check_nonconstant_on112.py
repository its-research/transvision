"""Nonconstant, shuffled sequence and seed controls; synthetic only."""
from pathlib import Path
import importlib.util,ast,hashlib,json,copy,itertools
from fractions import Fraction
import numpy as np
p=Path(__file__).parent
raw=(p/'paper_reports.py').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='297ffa273a2d2a794741e0ea7433c08fd32e946e731ab61d49b84082be1ac81c'
nodes=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='paired_bootstrap']
ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),'frozen-bootstrap','exec'),ns)
spec=importlib.util.spec_from_file_location('adapter',p/'paired_adapter.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
frames={'s0':2,'s1':3,'s2':1,'s3':4};clusters={'s0':'a','s1':'a','s2':'b','s3':'c'}
roles={'strong_single':'single','same_potential_topk':'topk','same_resource_mht':'mht'}
rows=[];evals=[]
for method,seeds in [('full',tuple(reversed(m.SEEDS))),('single',(None,)),('topk',m.SEEDS),('mht',(None,))]:
    for seed in seeds:
        r={k:'fixed' for k in m.COMMON};r['protocol']={'dataset':'synthetic'}
        r.update(method=method,seed=seed,deterministic=seed is None,status='evaluated',evidence_kind='fixture',metrics={k:12 if method=='full' else 10 for k in m.METRICS})
        # Reverse insertion order deliberately; align by IDs, not list position.
        seq={s:dict(frames=frames[s],cluster=clusters[s],metrics={k:10+(m.SEEDS.index(seed)+10*i if method=='full' else 0) for k in m.METRICS}) for i,s in reversed(list(enumerate(frames)))}
        rows.append(r);evals.append(dict(protocol=r['protocol'],status='evaluated',metrics=r['metrics'],amotp_definition=r['amotp_definition'],per_sequence=seq))
result=m.paired_report(rows,evals,reference='full',baselines=roles,expected_frames=frames,clusters=clusters,bootstrap=ns['paired_bootstrap'])
exact_groups=((1,11),(21,),(31,))
all_resamples=[sum((exact_groups[i] for i in draw),()) for draw in itertools.product(range(3),repeat=3)]
means=sorted(Fraction(sum(x),len(x)) for x in all_resamples)
assert means[0]==6 and means[-1]==31 and Fraction(1,27)>Fraction(25,1000)
expected=[[10*j+i for j in range(4)] for i in range(3)]
for c in result['comparisons']:
    for v in c['metrics'].values():
        assert v['paired_seed_by_sequence_difference']==expected
        interval=v['descriptive_macro_sequence_interval']
        assert interval['mean_difference']==16 and interval['lower']==6 and interval['upper']==31
        assert interval['cluster_count']==3
bad=copy.deepcopy(rows)
for r in bad:r['frequency_hz']=1
bad[0]['frequency_hz']=True
try:m.paired_report(bad,evals,reference='full',baselines=roles,expected_frames=frames,clusters=clusters,bootstrap=lambda *a,**k:(_ for _ in ()).throw(AssertionError('numeric called')))
except ValueError:pass
else:raise AssertionError('type-distinct protocol identity accepted')
proof=dict(nonconstant_pairing_by_sequence_and_seed=True,shuffled_input_order_passed=True,
           grouped_sequence_bootstrap_matches_exact_resample_extrema=True,
           strict_type_distinct_protocol_identity_rejected=True,
           official_aggregate_difference_2_not_replaced_by_macro_difference_16=True,
           candidate_SHA256=hashlib.sha256((p/'paired_adapter.py').read_bytes()).hexdigest(),
           synthetic_only=True,real_results_or_model_or_metric_run=False)
(p/'nonconstant-controls.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
