"""Read back supplied complete cases with the exact full81 per-case loop; partial coverage is never full81 acceptance."""
import argparse,ast,datetime,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent
JOIN=P/'join_full81_qualified_prefix_structure_candidate.py'
JOIN_SHA='5d27f8d74630e81fe00464fbc003272bbd460f9595d4b9ab7c31648447e8ebb8'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def require_subset(cases,expected):
 keys=[(c['seed'],c['sequence_id'],c['delay_us']) for c in cases]
 assert 0<len(keys)<=81 and len(set(keys))==len(keys),'duplicate or empty case subset'
 assert set(keys)<=set(expected),'case absent from original full81'
def verify(index_path,index_sha):
 assert sha(JOIN)==JOIN_SHA
 spec=importlib.util.spec_from_file_location('strict_qualified_join',JOIN);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 # Execute the actual complete join preamble and unchanged per-case loop. Skip only its full81 coverage requirement and full81 totals for this explicitly partial inventory.
 tree=ast.parse(JOIN.read_bytes());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='join')
 loop=next(n for n in fn.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='case')
 preamble=fn.body[:fn.body.index(loop)]
 coverage=[n for n in preamble if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='require_coverage'];assert len(coverage)==1
 preamble=[n for n in preamble if n is not coverage[0]]
 namespace=dict(vars(m),index_path=Path(index_path),index_sha=index_sha)
 exec(compile(ast.Module(body=preamble,type_ignores=[]),str(JOIN),'exec'),namespace)
 require_subset(namespace['idx']['cases'],namespace['expected'])
 exec(compile(ast.Module(body=[loop],type_ignores=[]),str(JOIN),'exec'),namespace)
 assert sha(JOIN)==JOIN_SHA
 return {'at':datetime.datetime.now().astimezone().isoformat(),'index':str(index_path),'index_sha256':index_sha,'join_sha256':JOIN_SHA,'exact_complete_join_per_case_loop_executed':True,'counts':namespace['totals'],'cases':namespace['results'],'partial_subset_only':True,'full81_join_executed':False,'full81_accepted':False,'independent_metrics_complete':False,'same_resource_comparisons_complete':False,'A_K_complete':False}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--index',required=True,type=Path);ap.add_argument('--index-sha256',required=True);ap.add_argument('--output',required=True,type=Path);a=ap.parse_args();assert not __import__('sys').flags.optimize and not a.output.exists()
 result=verify(a.index,a.index_sha256)
 with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 print(json.dumps({'complete_cases_readback':result['counts'],'full81_accepted':False,'result':str(a.output)}))
if __name__=='__main__':main()
