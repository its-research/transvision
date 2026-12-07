"""Prepare one source-bound join per revised archive; dispatch only after six receipts."""
import argparse
import ast
import json
from build_revised_fresh import sources
from collect_revised_unit_receipts import ROUTES
from prepare_control_census import ClearML, ROOT, digest, encoded, enqueue_on_idle_four, register_derived_task, save_once
from start_revised_structure_causal import replace_once
from start_revised_raw_factors import POOLS

PARENT = 'c8e22daf64604019b534a8d52520e6d0'
PARENT_SHA = '19fd4293297f5961a48dad9fd621dd8844373a0c3e9901726eef9bb948a5f85e'


def build(source, spec, routes, pins, revision, *, historical=None):
    assert digest(source.encode()) == PARENT_SHA
    files = sources()
    helper = (ROOT/'revised_fresh_source_binding.py').read_text()
    if historical:
        files['historical_fresh_driver.py'] = (ROOT/'historical_fresh_driver.py').read_text()
        helper = replace_once(helper, "'30394bff2b934de39901ea67c96eb187'", repr(routes['fresh_state']))
        helper = replace_once(helper, "'279a1f285a03f0e0705c7e03af55c15852ef300bed42ad6f978385a531ca0a1d'",
                              repr(pins['fresh_state']))
        helper = replace_once(helper, "files['revised_fresh_driver.py']", "files['historical_fresh_driver.py']")
        helper = replace_once(helper, "b['trigger_witnesses_verified'] == {34:209,43:32}[unit]",
            "b['unit'] == unit and b['automatic_retry'] is False and "
            "b['prior_ci_review_sha256'] == " + repr(historical['review_sha256']) +
            " and b['readback_sha256'] == " + repr(historical['readback']['sha256']))
    if historical and spec['unit'] in (52,62):
        from prepare_logged_fresh62 import RECORD, rank_files
        if spec['unit']==52 or (RECORD.exists() and routes['fresh_state']==json.loads(RECORD.read_bytes())['task']):
            rank_files(files)
            for old,new in [('== 4','== 8'),('expected_coverage(db,4)','expected_coverage(db,8)'),
                            ('expected,4,dbsha','expected,8,dbsha')]:
                assert old in helper
                helper=helper.replace(old,new)
    if historical and 'quartet_files' in historical:
        assert spec['unit'] in (44,71,75,78)
        bundled = historical['quartet_files']
        assert bundled['revised_oracle.py'] == files['revised_oracle.py']
        assert bundled['runtime_readonly.py'] == files['runtime_readonly.py']
        files.update(bundled)
        helper = replace_once(helper, "    assert e['source_sha256']", """    assert e['kernel_adapter_sha256'] == files['quartet_prefix_kernel.py']
    assert e['kernel_loader_sha256'] == files['bounded_kernel_oracle.py']
    assert e['source_sha256']""")
        assert helper.count('== 4') == 2
        helper = helper.replace('== 4', '== 16')
        helper = replace_once(helper, 'expected_coverage(db,4)', 'expected_coverage(db,16)')
        helper = replace_once(helper, 'expected,4,dbsha', 'expected,16,dbsha')
    compile(helper,'revised_fresh_source_binding.py','exec')
    start = source.index('        raw_task=')
    end = source.index('        missing=', start)
    source = source[:start] + '        routes='+repr(routes)+'\n' + source[end:]
    source = replace_once(source, "source_task=Task.get_task(task_id='67175ab3dbe149a59d77606a8b710e8e')",
                          "source_task=Task.get_task(task_id="+repr(historical['readback']['task'] if historical else routes['raw'])+")")
    source = replace_once(source,"key='unit%d-complete-resume'%n","key=spec['archive_key']")
    # Only the exceptional fresh receipt uses the independent, content-bound database readback.
    source = replace_once(source,"and require_readout_path(binding['database'], case[kind])",
        "and (fresh_binding_ok() if kind=='fresh_state' else require_readout_path(binding['database'], case[kind]))")
    source = replace_once(source,'    ast.fix_missing_locations(loop)',"""    retry, = [node for node in ast.walk(loop) if isinstance(node,ast.Assert) and ast.unparse(node.test)=="binding['automatic_retry'] is False"]
    retry.test=ast.parse("fresh_binding_ok() if kind=='fresh_state' else binding['automatic_retry'] is False",mode='eval').body
    ast.fix_missing_locations(loop)""")
    start = source.index("                    if ref == refs['structure']:")
    end = source.index('                    assert str(p)',start)
    source = source[:start]+"                    assert p.name=='sequence.sqlite'\n"+source[end:]
    start = source.index("                    elif kind=='fresh_state':")
    end = source.index('                    else:raise AssertionError',start)
    source = source[:start]+"""                    elif kind=='fresh_state':
                        assert actual==FILE_PINS['revised_fresh_driver.py'] and fresh_binding_ok()
"""+source[end:]
    source = replace_once(source, '                case={',"""                assert r['reference_sha256']==REVISION and r['pair_sha256']==spec['pair_sha256']
                for kind,ref in refs.items():
                    assert ref['task']==routes[kind] and lookup(ref['task']).data.script.diff is not None
                    assert sha_code(lookup(ref['task']).data.script.diff)==TASK_PINS[kind]
                for name,text in BINDING_FILES.items():
                    (d/name).write_text(text)
                sys.path.insert(0,str(d))
                from revised_fresh_source_binding import bind_reopened_database
                fr=refs['fresh_state']
                proof=bind_reopened_database(db,Path(fr['path']),{k:v for k,v in fr.items() if k!='path'},
                    lookup(fr['task']).data.script.diff,FILE_PINS,REVISION,n)
                sidecar=d/'reopened-binding.json'
                sidecar.write_text(json.dumps(proof,allow_nan=False))
                assert task.upload_artifact(f'unit{n}-reopened-fresh-state-binding',sidecar,wait_on_upload=True)
                def fresh_binding_ok():
                    return (proof['database_sha256']==sha(db) and Path(proof['reopened_database']).resolve()==db.resolve()
                        and proof['automatic_retry'] is False and proof['numerical_receipt']['sha256']==sha(fr['path']))
                case={""")
    source = replace_once(source,'require_semantic_entry=bind_kind)', 'require_semantic_entry=bind_kind,fresh_binding_ok=fresh_binding_ok)')
    source = replace_once(source,'case_acceptance_verified=True)',"case_acceptance_verified=True,reference_sha256=REVISION,pair_sha256=r['pair_sha256'],reopened_binding_sha256=sha(sidecar))")
    if historical:
        source = replace_once(source, "key=spec['archive_key'],**spec['archive']", "**spec['archive']")
        source = replace_once(source, "r['reference_sha256']==REVISION and r['pair_sha256']==spec['pair_sha256']",
            "source['sha256']==" + repr(historical['readback']['sha256']) +
            " and r['prior_ci_review_sha256']==" + repr(historical['review_sha256']) +
            " and r['prior_ci_review_task']==" + repr(historical['review_task']))
        source = replace_once(source, "pair_sha256=r['pair_sha256']", "prior_ci_review_sha256=r['prior_ci_review_sha256']")
        source = replace_once(source, "actual==FILE_PINS['revised_fresh_driver.py'] and fresh_binding_ok()",
            "actual==FILE_PINS['historical_fresh_driver.py'] and fresh_binding_ok() and "
            "open_case_report(b['database'],refs['fresh_state']) and b['automatic_retry'] is False")
    node, = [n for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='SPECS']
    lines=source.splitlines(True)
    lines[node.lineno-1:node.end_lineno]=['SPECS='+repr([spec])+'\n']
    src=''.join(lines)
    insert = src.index('def join_available_cases(')
    constants=dict(BINDING_FILES={'parallel_fresh_state.py':files['parallel_fresh_state.py'],'revised_fresh_source_binding.py':helper},
                   FILE_PINS={k:digest(v.encode()) for k,v in files.items()},TASK_PINS=pins,REVISION=revision)
    src=src[:insert]+''.join(k+'='+repr(v)+'\n' for k,v in constants.items())+src[insert:]
    src=replace_once(src,"'10.100.34.18-A100:gpu4,5,6,7') and not sys.flags.optimize",
                     "'10.100.34.18-A100:gpu4,5,6,7','10.100.34.27-3090:gpu4,5,6,7') and not sys.flags.optimize")
    compile(src,'join_revised.py','exec')
    return src


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch',action='store_true')
    args=parser.parse_args()
    c=ClearML()
    parent=c.get_task(PARENT)
    regs={k:json.loads((ROOT/f'revised-{k}-task.json').read_bytes()) for k in ROUTES}
    regs['conditional-action']=json.loads((ROOT/'revised-conditional-action-3090-task.json').read_bytes())
    routes={kind:regs[label]['task'] for label,kinds in ROUTES.items() for kind in kinds}
    pins={kind:regs[label]['source_sha256'] for label,kinds in ROUTES.items() for kind in kinds}
    revision=digest((ROOT/'project-acceptance-reference.json').read_bytes())
    assert all(r['reference_sha256']==revision for r in regs.values())
    keys={tid:{a['key'] for a in c.get_task(tid)['execution'].get('artifacts',[])} for tid in set(routes.values())}
    for row in regs['raw-factors']['specs']:
        n=row['unit']
        spec=dict(row['spec'],unit=n,producer=row['producer'],archive=row['archive'],archive_key=row['archive_ref']['key'],
                  pair_sha256=row['pair_sha256'],factor_rows=row['spec']['expected_original_factor_rows'])
        src=build(parent['script']['diff'],spec,routes,pins,revision)
        pin=digest(src.encode())
        missing=[k for k,t in routes.items() if f'unit{n}-independent-{k}' not in keys[t]]
        print(n,'source',pin,'missing',missing,flush=True)
        if missing or not args.dispatch:
            continue
        task=register_derived_task(c,parent,f'V2V revised CI unit{n} strict join '+pin[:14],'join_revised.py',src)
        save_once(ROOT/f'revised-unit{n}-join-task.json',encoded(dict(task=task['id'],parent=PARENT,source_sha256=pin,reference_sha256=revision)))
        if task['status']=='created':
            hosts={'GPU4-A100':POOLS['GPU4-A100']}
            admitted=c.get_task(regs['conditional-action']['task'])
            if admitted['status']=='completed' and admitted['last_worker']=='10.100.34.27-3090:gpu4,5,6,7' and admitted['container']['image']==parent['container']['image']:
                listeners=c._api('workers.get_all',{})['workers']
                idle={w['id'] for w in listeners if not w.get('task') and any(q['name']=='GPU4-3090' for q in w.get('queues',[]))}
                if idle=={admitted['last_worker']}:
                    hosts['GPU4-3090']='10.100.34.27-3090'
            print(enqueue_on_idle_four(c,task['id'],pool_hosts=hosts))


if __name__=='__main__':
    main()
