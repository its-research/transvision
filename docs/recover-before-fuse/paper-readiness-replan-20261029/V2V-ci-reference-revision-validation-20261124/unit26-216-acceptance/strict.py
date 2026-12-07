"""Verify the registered full81 per-case assertions for unit 26 only."""
import ast,hashlib,json,sys
from pathlib import Path
def sha(path):return hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
def read(path):return json.loads(path.read_bytes())
def strict():
    out=Path('/result')
    db=Path('/work/archive.sqlite')
    core=Path('/inputs/frozen-case-join.py')
    assert sha(core)=='c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
    proof=read(out/'unit26-six-join.json');spec=read(Path('/inputs/spec.json'))
    assert sha(db)==spec['database']['sha256']==proof['database_sha256']
    rev=sha(Path('/inputs/reference.json'))
    assert rev==proof['reference_sha256']
    case={k:spec['case'][k] for k in ('sequence_id','seed','delay_us')}
    case['database']={'path':str(db),'sha256':sha(db)}
    for k,pin in proof['reports'].items():
        p=out/f'unit26-independent-{k}.json';assert sha(p)==pin['sha256'] and p.stat().st_size==pin['bytes']
        case[k]=dict(path=str(p),**pin)
    tree=ast.parse(core.read_bytes());tree.body.pop()
    scope={'__name__':'unit26_strict'};exec(compile(tree,str(core),'exec'),scope)
    j=next(x for x in tree.body if getattr(x,'name','')=='join')
    loop=next(n for n in j.body if isinstance(n,ast.For) and getattr(n.target,'id','')=='case')
    def coverage(cases,expected):assert cases==[case] and scope['key'](case) in expected
    def entry(kind,b):
        if kind!='fresh_state':assert b['entry_sha256']==scope['SEMANTIC_ENTRY'];return
        assert b['reference_sha256']==rev and b['prior_ci_review_sha256']==proof['review_sha256']
        assert b['readback_sha256']==proof['readback_sha256'] and b['entry_sha256']==sha(Path('/work/historical_fresh_driver.py'))
        report=read(out/'unit26-independent-fresh_state.json')
        ex=report['parallel_execution'];assert ex['rank_coverage_complete'] and ex['per_process_blas_threads_verified'] and ex['workers_used']==16
        assert ex['source_sha256']==sha(Path('/work/parallel_fresh_state.py')) and ex['oracle_sha256']==b['revised_oracle_sha256']==sha(Path('/work/revised_oracle.py'))
    p=out/'strict-case-index.json';p.write_text(json.dumps({'cases':[case]},sort_keys=True))
    scope.update(require_coverage=coverage,require_semantic_entry=entry,index_path=p,index_sha=sha(p))
    exec(compile(ast.Module(body=j.body[:j.body.index(loop)+1],type_ignores=[]),str(core),'exec'),scope)
    t=scope['totals']; assert (t['cases'],t['events'],t['rows'])==(1,spec['case']['events'],spec['case']['expected_original_factor_rows'])
    proof.update(strict_case_totals=t,strict_loop_sha256=sha(core))
    p=out/'unit26-revised-six-check-join.json';p.write_text(json.dumps(proof,sort_keys=True))
    print('strict case joined',sha(p),t,flush=True)
if __name__=='__main__':strict()
