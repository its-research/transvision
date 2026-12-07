"""Synthetic adapter controls, using the unchanged original bootstrap AST."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,datetime
import numpy as np

p=Path(__file__).parent
raw=(p/'paper_reports.py').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='297ffa273a2d2a794741e0ea7433c08fd32e946e731ab61d49b84082be1ac81c'
tree=ast.parse(raw);nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='paired_bootstrap']
assert len(nodes)==1
ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),'original-bootstrap','exec'),ns)
spec=importlib.util.spec_from_file_location('paired_candidate',p/'paired_adapter.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
frames={'s0':2,'s1':3,'s2':1,'s3':4};clusters={'s0':'a','s1':'a','s2':'b','s3':'c'}
baselines={'strong_single':'single','same_potential_topk':'topk','same_resource_mht':'mht'}
records=[];evaluations=[]
for method,seeds in [('full',m.SEEDS),('single',(None,)),('topk',m.SEEDS),('mht',(None,))]:
    for seed in seeds:
        metrics={k:12 if method=='full' else 10 for k in m.METRICS}
        r=dict(method=method,seed=seed,deterministic=seed is None,status='evaluated',
               evidence_kind='fixture',metrics=metrics)
        r.update({k:'fixed' for k in m.COMMON});r['protocol']={'dataset':'synthetic'}
        e=dict(status='evaluated',protocol=r['protocol'],metrics=metrics,
               amotp_definition=r['amotp_definition'],per_sequence={
                   s:dict(frames=n,cluster=clusters[s],metrics=dict(metrics)) for s,n in frames.items()})
        records.append(r);evaluations.append(e)
def run(rows,evals,roles=baselines,bootstrap=ns['paired_bootstrap']):
    return m.paired_report(rows,evals,reference='full',baselines=roles,
                           expected_frames=frames,clusters=clusters,bootstrap=bootstrap)
result=run(records,evaluations)
assert len(result['comparisons'])==3 and result['sequences']==sorted(frames)
for comparison in result['comparisons']:
    for metric,v in comparison['metrics'].items():
        interval=v['descriptive_macro_sequence_interval']
        assert interval['mean_difference']==interval['lower']==interval['upper']==2
        assert interval['draws']==10000 and interval['seed']==1337 and interval['cluster_count']==3
        assert v['paired_seed_by_sequence_difference']==[[2]*4]*3
assert not result['official_aggregate_recomputed'] and not result['full_paper_qualified']
checks=['original bootstrap source SHA and AST reused','all three compulsory comparisons produced',
        'all three seeds retained in cluster resampling','deterministic controls broadcast without pseudo-seeds',
        'complete signed per-sequence differences','fixed1337 and10000 draws',
        'macro interval not official aggregate or publication acceptance']
def refused(label,edit):
    rows,evals,roles=copy.deepcopy(records),copy.deepcopy(evaluations),dict(baselines)
    edit(rows,evals,roles)
    def never(*a,**k):raise AssertionError('numeric bootstrap called before admission rejected')
    try:run(rows,evals,roles,never)
    except (ValueError,KeyError):checks.append(label)
    else:raise AssertionError(label)
refused('missing seed rejected',lambda r,e,b:(r.pop(0),e.pop(0)))
refused('duplicate seed rejected',lambda r,e,b:(r.append(copy.deepcopy(r[0])),e.append(copy.deepcopy(e[0]))))
refused('missing sequence rejected',lambda r,e,b:e[0]['per_sequence'].pop('s0'))
refused('changed cluster rejected',lambda r,e,b:e[0]['per_sequence']['s0'].update(cluster='wrong'))
refused('changed frames rejected',lambda r,e,b:e[0]['per_sequence']['s0'].update(frames=True))
refused('nonfinite metric rejected',lambda r,e,b:e[0]['per_sequence']['s0']['metrics'].update(HOTA=float('nan')))
refused('changed input identity rejected',lambda r,e,b:r[0].update(detector_sha256='changed'))
refused('changed AMOTP definition rejected',lambda r,e,b:e[0].update(amotp_definition='wrong'))
refused('mixed fixture and real rejected',lambda r,e,b:r[0].update(evidence_kind='real'))
refused('missing mandatory comparator rejected',lambda r,e,b:b.pop('same_resource_mht'))
refused('deterministic seed fabrication rejected',lambda r,e,b:r[3].update(seed=1337))
proof=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,
           candidate_SHA256=hashlib.sha256((p/'paired_adapter.py').read_bytes()).hexdigest(),
           original_numeric_source_SHA256=hashlib.sha256(raw).hexdigest(),
           synthetic_only=True,actual_results_or_model_or_metrics_loaded=False,
           formal_entry_replaced=False,full_K_qualified=False)
(p/'software-controls.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
