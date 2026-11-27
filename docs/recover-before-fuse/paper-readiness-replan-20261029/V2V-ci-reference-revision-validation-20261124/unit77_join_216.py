"""Reopen the source archive and execute the original six-check case assertions on 216."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

I=Path('/inputs')
F=Path('/fresh77')
O=Path('/result')
ID='8a52f21f6a004c4f8c993118033b29e2'
FRESH='ssh216:unit77-fresh-state:'+ID
PIN='46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d'
TEMPLATE_PIN='26bd434c5366f3dc8a75993782e6b7a4fa767760f40aa5be1fef92b5e4bb5902'


def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def doc(p):
    return json.loads(p.read_bytes())


def replace(src, old, new):
    if src.count(old)!=1:raise ValueError(old)
    return src.replace(old,new)


def bind_fresh(db, ref, archive, pins):
    assert sha(I/'parallel_fresh_state.py')=='66125a0d2aca959101433349f3059e3b08cbc85b2179283cd7568479d243e17c'
    from parallel_fresh_state import expected_coverage,aggregate_shards
    report=doc(F/'science/result.json');b=report['binding'];e=report['parallel_execution']
    t=doc(F/'terminal.json');g=doc(F/'source-gate.json');steps=doc(F/'step-readback.json')
    assert t['scope']=='unit77_fresh_state' and t['unit']==77 and t['status']=='passed' and t['automatic_retry'] is False
    assert doc(F/'science/terminal.json')['failure'] is None
    assert t['step_readback_sha256']==sha(F/'step-readback.json') and t['source_gate_sha256']==sha(F/'source-gate.json')
    assert t['report_sha256']==ref['sha256']==sha(F/'science/result.json') and ref['task']==FRESH
    assert report['result']==t['result'] and b==doc(F/'science/binding.json') and b['kind']=='fresh_state'
    assert b['database']=='/production-db.sqlite' and g['input_sha256']==sha(db)==sha(Path(b['database']))==e['database_sha256']==b['database_sha256']==PIN
    assert g['archive']==archive and g['unit']==77 and g['invocation_id']==steps['attempt']==ID
    assert g['comparison_sha256']==sha(Path('/qualification77/bounded.json'))=='f4eefbbd3ebc4d01633a70b51c8239df70eb74eb2e3a6b46c5121ca022ec7ef9'
    assert sha(Path('/qualification77/comparison-summary.json'))=='ec65e1743d87c00be752ded2e1eec6ad88c0955d94e67840e4e381d96d9c6419'
    assert g['frozen_preflight']['complete_original_control_and_source_gate_passed'] and g['negative_controls_passed']==4
    assert (b['original_source_sha256'],b['qualified_candidate_sha256'],b['qualification_readback_sha256'],b['reference_qualified_entry_sha256'])==pins
    assert b['runtime_route_sha256']==g['route_sha256']=='186cdd38e9fbe9b956a0300c913c0ff6cbe1a540dd5e6b19453c63fd49e1b807'
    assert b['entry_sha256']=='367d1cfc34cd56871a5decb385dfc13681e4c36be18756dc8654b0c5fabc20e5'
    assert b['requested_cpu_processes']==g['workers']==e['workers_used']==e['workers']==8
    assert b['original_checker_replaced'] is e['original_oracle_file_modified'] is False and report['thread_settings_unchanged'] is True
    assert b['parallel_engine_sha256']==g['engine_sha256']==e['source_sha256']=='2ce22dc8892ee9179814caf37ab797f081e0293e0cc4cef719e7af673035eb30'
    assert e['oracle_sha256']==pins[1] and e['rank_coverage_complete'] and e['per_process_blas_threads_verified']
    expected=expected_coverage(db,8)
    assert expected==e['independent_row_coverage'] and aggregate_shards(e['shards'],expected,8,PIN)==report['result']
    assert set(steps['log_sha256'])=={f'rank-{i}.jsonl' for i in range(8)} and len({s['pid'] for s in e['shards']})==8
    for shard in e['shards']:
        r=shard['rank'];key=f'rank-{r}.jsonl';last=steps['by_rank'][str(r)]
        assert sha(F/'steps'/key)==steps['log_sha256'][key] and last['kind']=='end' and last['pid']==shard['pid']
        assert last['attempt']==ID and all(last[k]==shard['result'][k]==expected[k+'_by_rank'][r] for k in ('states','events','predictions'))
        assert shard['oracle_sha256']==pins[1] and shard['numpy_version']==b['NumPy']=='1.26.4'
        lib,=shard['BLAS'];assert lib['sha256']=='9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5' and lib['RTLD_NOLOAD'] and all(i['threads']==1 for i in lib['interfaces']) and lib['interfaces']
    assert all(steps['completed'][k]==expected[k] for k in ('states','events','predictions'))
    return dict(unit=77,database_sha256=PIN,numerical_receipt=ref,states=expected['states'],events=expected['events'],
                predictions=expected['predictions'],terminal_sha256=sha(F/'terminal.json'),
                source_gate_sha256=t['source_gate_sha256'],step_readback_sha256=t['step_readback_sha256'],rank_coverage=expected)


def main():
    stage=doc(I/'stage.json')
    assert all(sha(I/p)==pin for p,pin in stage['files'].items())
    source=I/'registered-join.py'
    assert sha(source)==stage['template_sha256']==TEMPLATE_PIN
    s=source.read_text()
    tree=ast.parse(s)
    n,=[a for a in tree.body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')=='SPECS']
    spec,=[x for x in ast.literal_eval(n.value) if x['unit']==77]
    s=replace(s,ast.get_source_segment(s,n),'SPECS='+repr([spec]))
    s=replace(s,'        missing=[name',f"        routes['fresh_state']={FRESH!r}\n        missing=[name")
    s=replace(s,"                    if ref == refs['structure']:", """                    if ref == refs['fresh_state']:
                        return p==Path('/production-db.sqlite') and sha(p)==sha(db)==r['database']['sha256'] and sha(ref['path'])==ref['sha256']
                    if ref == refs['structure']:""")
    s=replace(s,'                def bind_kind(kind,b):',"""                def bind_kind(kind,b):
                    if kind=='fresh_state':
                        assert b==json.loads(Path(refs[kind]['path']).read_bytes())['binding']
                        reopened=bind_fresh(db,{k:v for k,v in refs[kind].items() if k!='path'},source_archive,FRESH_PINS)
                        save('reopened-fresh-state-binding',reopened)
                        return""")
    tree=ast.parse(s)
    blocked={'import requests','from clearml import Task','from clearml.backend_api.session import Session'}
    tree.body=[n for n in tree.body if not (isinstance(n,(ast.Import,ast.ImportFrom)) and ast.unparse(n) in blocked)]
    assert ast.unparse(tree.body[-1])=="if __name__ == '__main__':\n    main()"
    tree.body.pop()
    refs={}
    def add(ref,path):
        assert sha(path)==ref['sha256'] and path.stat().st_size==ref['bytes']
        refs[ref['task'],ref['key']]=(ref,path)
    for name,ref in stage['refs'].items():add(ref,I/name)
    fresh=F/'science/result.json'
    add(dict(task=FRESH,key='unit77-independent-fresh_state',bytes=fresh.stat().st_size,sha256=sha(fresh)),fresh)
    add(stage['archive'],Path('/registered/unit77-complete-resume.tar.gz'))
    def get_task(task_id):
        return SimpleNamespace(id=task_id,artifacts={k:SimpleNamespace(hash=r['sha256'],size=r['bytes']) for (tid,k),(r,p) in refs.items() if tid==task_id})
    def read_source(ref,dest):
        expected,p=refs[ref['task'],ref['key']];assert ref==expected
        with p.open('rb') as f,dest.open('xb') as out:shutil.copyfileobj(f,out,2**20)
        assert sha(dest)==ref['sha256']
    def save(key,data):
        (O/(key+'.json')).write_text(json.dumps(data,sort_keys=True,allow_nan=False)+'\n')
    def upload(key,path,wait_on_upload):
        assert wait_on_upload and key in ('unit77-strict-six-check-join','strict-join-summary')
        shutil.copyfile(path,O/(key+'.json'));return True
    scope=dict(__name__='registered_join_77',Task=SimpleNamespace(get_task=get_task),bind_fresh=bind_fresh,source_archive=stage['archive'],save=save)
    exec(compile(tree,str(source),'exec'),scope)
    add(scope['ASSET'],Path('/registered/qualified-fresh-state-controls.tar.gz'))
    scope['download_registered']=read_source
    with tempfile.TemporaryDirectory(dir='/clearml_agent_cache',prefix='v2v-77-join-') as tmp:
        scope['join_available_cases'](SimpleNamespace(upload_artifact=upload),Path(tmp))
    print('six frozen case checks passed',doc(O/'unit77-strict-six-check-join.json')['database_sha256'],flush=True)


if __name__=='__main__':main()
