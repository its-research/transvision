"""Bind unit 80's six reports and revised-CI evidence to its original archive."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from unit80_fresh_216 import BASE, FS, PIN, REV, WORKERS, doc, pin, save, sha

CORE_SHA = 'c56192857e5cf8c7c8a02d9b40e88628118b160710841a36e75b43a7ac487ebc'
TEMPLATE_SHA = '26bd434c5366f3dc8a75993782e6b7a4fa767760f40aa5be1fef92b5e4bb5902'
AUTHORITY = BASE.parent/'V2V-unit77-acceptance-join-20261127/authority'
TEMPLATE = AUTHORITY.parent/'inputs/registered-join.py'
CONTROL_PATH = '/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-0000/replay/sequence-0.sqlite'
KINDS = ('raw','factors','structure','causal','fresh_state','conditional_action_search')


def join_inside():
    from parallel_fresh_state import aggregate_shards, expected_coverage
    from unit77_steps import summary

    out = Path('/result')
    files = Path('/registered')
    run = Path('/fresh')
    database = pin(Path('/production-db.sqlite'), PIN)
    plan = doc(files/'source-plan.json')
    gate = doc(Path('/source-verified.json'))
    refs = plan['registered']
    assert gate['references']==refs and gate['revision']==plan['revision']==REV
    assert gate['database']==plan['database'] and gate['archive']==refs['archive.tar.gz']
    assert gate['unit']==plan['unit']==80 and len(gate['members'])==5
    for name,ref in refs.items():
        if name!='archive.tar.gz':
            assert pin(files/name,ref['sha256']).stat().st_size==ref['bytes']
    term=doc(run/'terminal.json')
    assert term['status']=='passed' and term['automatic_retry'] is False and term['database_sha256']==PIN
    fresh=pin(run/'fresh-state.json',term['result_sha256'])
    report=doc(fresh)
    b=report['binding']
    assert b['reference_sha256']==REV and b['database_sha256']==PIN
    assert b['prior_ci_review_sha256']==refs['roundoff-review.json']['sha256']
    assert b['readback_sha256']==refs['archive-readback.json']['sha256']
    runtime=doc(run/'runtime-sources.json')
    for name,h in runtime.items():
        pin(Path('/runtime')/name,h)
    assert b['entry_sha256']==runtime['unit80_fresh_216.py']
    steps=doc(pin(run/'step-readback.json',term['step_readback_sha256']))
    assert set(steps['log_sha256'])=={f'rank-{i}.jsonl' for i in range(WORKERS)}
    for name,h in steps['log_sha256'].items():
        pin(run/'steps'/name,h)
    fresh_steps=summary(run/'steps',report)
    assert fresh_steps['completed']==steps['completed'] and fresh_steps['attempt']==steps['attempt']
    expected=expected_coverage(database,WORKERS)
    e=report['parallel_execution']
    assert e['independent_row_coverage']==expected and e['source_sha256']==runtime['parallel_fresh_state.py']
    assert e['workers']==e['workers_used']==WORKERS and e['oracle_sha256']==b['revised_oracle_sha256']
    assert e['per_process_blas_threads_verified'] and e['rank_coverage_complete']
    assert aggregate_shards(e['shards'],expected,WORKERS,PIN)==report['result']
    template=ast.parse(pin(Path('/registered-join.py'),TEMPLATE_SHA).read_bytes())
    decl,=[n for n in template.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='ORIGINAL_JOIN']
    core=ast.literal_eval(decl.value)
    core_file=out/'frozen-case-join.py'
    with core_file.open('x') as f:
        f.write(core)
    pin(core_file,CORE_SHA)
    tree=ast.parse(core)
    assert ast.unparse(tree.body[-1]).startswith("if __name__ == '__main__':")
    tree.body.pop()
    scope=dict(__name__='frozen_join80')
    exec(compile(tree,str(core_file),'exec'),scope)
    scope['require_complete_qualification']()
    join=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='join')
    loop=next(n for n in join.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='case')
    checks=[n for n in ast.walk(loop) if isinstance(n,ast.Assert) and ast.unparse(n.test)==
            "binding['database_sha256'] == dbsha and pathlib.Path(binding['database']).resolve() == dbpath.resolve()"]
    check,=checks
    check.test=ast.parse("binding['database_sha256'] == dbsha and report_path_matches(binding,kind,dbpath)",mode='eval').body
    ast.fix_missing_locations(loop)
    case=dict(seed=3407,sequence_id='testoutput_CAV_data_2022-03-21-09-35-07_7',delay_us=200000,
              database=dict(path=str(database),sha256=PIN))
    source_refs={}
    for kind in KINDS:
        name=kind+'.json'
        if kind=='fresh_state':
            path=fresh
            ref=dict(task='ssh216:unit80-fresh-state:'+steps['attempt'],
                     key='unit80-independent-fresh_state',bytes=path.stat().st_size,sha256=sha(path))
        else:
            path=files/name
            ref=refs[name]
        case[kind]=dict(path=str(path),**ref)
        source_refs[kind]=ref

    def restrict_host_scope(cases, available):
        assert cases==[case] and scope['key'](case) in available

    def report_path_matches(binding, kind, dbpath):
        src=Path(binding['database'])
        if kind=='fresh_state':
            assert src==database==dbpath and binding==b
        else:
            assert src.is_absolute() and '..' not in src.parts and src.name=='sequence.sqlite'
            assert src.is_relative_to('/clearml_agent_cache') and binding==doc(files/(kind+'.json'))['binding']
        return True

    def bind_semantic(kind,binding):
        if kind=='fresh_state':
            assert binding==b and src_entry==binding['entry_sha256']
        else:
            assert binding['entry_sha256']==scope['SEMANTIC_ENTRY']

    src_entry=runtime['unit80_fresh_216.py']
    index=out/'report-index.json'
    save(index,dict(cases=[case]))
    scope.update(index_path=index,index_sha=sha(index),require_coverage=restrict_host_scope,
                 report_path_matches=report_path_matches,require_semantic_entry=bind_semantic)
    exec(compile(ast.Module(body=join.body[:join.body.index(loop)],type_ignores=[]),str(core_file),'exec'),scope)
    exec(compile(ast.Module(body=[loop],type_ignores=[]),str(core_file),'exec'),scope)
    counts=scope['totals']
    assert (counts['cases'],counts['events'],counts['rows'])==(1,375,47936)
    assert expected['states']==80567 and expected['events']==375
    proof=dict(unit=80,case=[case['seed'],case['sequence_id'],case['delay_us']],
               case_acceptance_verified=True,revised_reference_applicability_verified=True,
               reference_sha256=REV,archive=gate['archive'],producer=gate['archive']['task'],
               database_sha256=PIN,archive_readback_sha256=refs['archive-readback.json']['sha256'],
               original_case_join_sha256=CORE_SHA,reports=source_refs,roundoff_report=refs['roundoff-review.json'],
               roundoff_rank_reports=[refs[f'roundoff-rank-{i}.json'] for i in range(8)],
               source_verified_sha256=sha(Path('/source-verified.json')),terminal_sha256=sha(run/'terminal.json'),
               step_readback_sha256=term['step_readback_sha256'],states=expected['states'],
               predictions=expected['predictions'],**counts)
    save(out/'unit80-revised-six-check-join.json',proof)
    print(json.dumps(dict(unit=80,events=375,factor_rows=47936,states=expected['states'],
                          sha256=sha(out/'unit80-revised-six-check-join.json'))),flush=True)


def run_join():
    out=BASE/'join-once'
    out.mkdir()
    done=BASE/'fresh-cpu4-once'
    entry=Path(__file__).resolve()
    sibling=entry.with_name('unit80_fresh_216.py')
    assert doc(done/'terminal.json')['status']=='passed'
    cmd=['bwrap','--unshare-all','--die-with-parent']
    mounts={'/registered':BASE/'inputs','/fresh':done,'/runtime':done/'runtime',
            '/production-db.sqlite':BASE/'original.sqlite','/registered-join.py':TEMPLATE,
            '/source-verified.json':BASE/'source-verified.json',
            '/Volumes/Data/test/recover-before-fuse':AUTHORITY,
            CONTROL_PATH:BASE.parent/'V2V-unit77/unit0-historical-source-once/sequence-0.sqlite'}
    for item in sorted(FS.iterdir()):
        if item.name in {'dev','proc','tmp','run','result','Volumes','scripts'} or '/'+item.name in mounts:
            continue
        cmd += ['--symlink',os.readlink(item),'/'+item.name] if item.is_symlink() else ['--ro-bind',str(item),'/'+item.name]
    for target,real in mounts.items():
        cmd += ['--ro-bind',str(real),target]
    cmd += ['--dir','/scripts','--ro-bind',str(entry),'/scripts/unit80_join_216.py',
            '--ro-bind',str(sibling),'/scripts/unit80_fresh_216.py']
    cmd += ['--dev','/dev','--proc','/proc','--tmpfs','/tmp','--tmpfs','/run',
            '--bind',str(out),'/result','--remount-ro','/','--clearenv',
            '--setenv','PATH','/usr/bin:/bin','--setenv','HOME','/tmp',
            '--setenv','PYTHONPATH','/runtime','--setenv','OPENBLAS_NUM_THREADS','1',
            '--chdir','/result','/usr/bin/python3.12','-Bu','/scripts/unit80_join_216.py','join']
    status=dict(unit=80,status='failed',automatic_retry=False)
    try:
        with (out/'console.log').open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        status.update(status='passed',receipt_sha256=sha(out/'unit80-revised-six-check-join.json'))
    except BaseException:
        status['error']=traceback.format_exc()
        raise
    finally:
        save(out/'terminal.json',status)


if __name__=='__main__':
    if sys.argv[1:]==['join']:
        join_inside()
    else:
        assert not sys.argv[1:]
        run_join()
