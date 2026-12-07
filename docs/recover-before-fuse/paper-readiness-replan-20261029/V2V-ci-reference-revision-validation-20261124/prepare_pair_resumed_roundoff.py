"""Run the two indicated independent QR roundoff checks on the numerical run's A100."""
import ast
import inspect
import json
import textwrap

from collect_revised_coverage import CoverageReader, document
from direct_ci_case import PREFILTER
from prepare_control_census import ROOT, digest, encoded, enqueue_on_idle_four, metadata_for, register_derived_task, save_once
from prepare_quartet_resumed_ci import HOST, RECORD as NUMERICAL, WORKERS
from prepare_same_sequence_ci_controls import assignments
from start_revised_structure_causal import replace_once

RECORD=ROOT/'resumed-roundoff-pair-50-59.json'
TEMPLATE='df9b01441fb94c98936391dd8e2a1ced'
TEMPLATE_SHA='fcb4d436c202aaeb19fd42f358d28b8584b477c88efa6fdad35d5bf063f6b2e5'
WIDTH=16


def indexed_handles(item):
    dbfile,root,c=item
    sys.path.insert(0,str(root))
    import verify_late_ci_histories as late
    prefix=f'pc{c}_'
    target=WORK/f'component-{c}.sqlite'
    with closing(sqlite3.connect(target,uri=True)) as shard:
        shard.execute('ATTACH DATABASE ? AS original',(dbfile.as_uri()+'?mode=ro&immutable=1',))
        for name,cols in [('prefixes',('h','previous_root','depth','root')),
                          ('states',('h','payload')),('observations',('i','state_us','source','node_id','raw'))]:
            table=prefix+name
            shard.execute(f'CREATE TABLE {table}({cols[0]} INTEGER PRIMARY KEY,'+','.join(cols[1:])+')')
            shard.execute(f'INSERT INTO main.{table} SELECT '+','.join(cols)+f' FROM original.{table}')
        shard.commit()
        handles=[h for h,_ in late.late_handles(shard,c)]
        assert len(handles)==len(set(handles))
        return c,handles


def build(template,rows,decision):
    assert digest(template.encode())==TEMPLATE_SHA
    constants=assignments(template,{'PROGRAM','DECISION','STAGE','ROWS','WORKERS'})
    assert decision==constants['DECISION']
    src=replace_once(constants['PROGRAM'],'NPROC=8','NPROC=16')
    src=replace_once(src,'def rank_run(',inspect.getsource(indexed_handles)+'\n\ndef rank_run(')
    first=src.index('            links={')
    end=src.index("    tick('complete')",first)
    src=src[:first]+"            with closing(database(WORK/f'component-{c}.sqlite')) as db:\n"+textwrap.indent(src[first:end],'    ')+src[end:]
    first=src.index('        for c, in conn.execute(')
    end=src.index('    assert all(groups)',first)
    src=src[:first]+"""        catalog=[c for c, in conn.execute('SELECT component FROM component_catalog ORDER BY component')]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(NPROC,mp_context=ctx) as pool:
        offset=0
        for index,(c,handles) in enumerate(pool.map(indexed_handles,[(db,root,c) for c in catalog]),1):
            assert c==catalog[index-1]
            for rank in range(NPROC):
                assigned=handles[(rank-offset)%NPROC::NPROC]
                if assigned:groups[rank].append((c,assigned))
            offset+=len(handles)
            if index==1 or index%20==0 or index==len(catalog):
                print('ROUND_COMPONENT',n,index,len(catalog),offset,flush=True)
"""+src[end:]
    compile(src,'review.py','exec')
    stage=dict(constants['STAGE'],units=rows)
    assert stage['decision_sha']==digest(decision.encode())
    changes=dict(ROWS=rows,WORKERS=list(WORKERS),STAGE=stage,PROGRAM=src)
    program=template
    for node in ast.parse(template).body:
        if isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None) in changes:
            name=node.targets[0].id
            program=replace_once(program,ast.get_source_segment(template,node),name+'='+repr(changes[name]))
    program=replace_once(program,'>= len(ROWS)*8','>= len(ROWS)*16')
    compile(program,'resumed_roundoff.py','exec')
    return program


def inputs(c):
    numerical=json.loads(NUMERICAL.read_bytes())
    parent=c.get_task(numerical['task'])
    assert parent['status']=='completed' and parent['last_worker'] in WORKERS
    assert digest(parent['script']['diff'].encode())==numerical['source_sha256']
    rows=[]
    for n in (50,59):
        key=f'unit{n}-resumed-ci-review'
        r,raw=document(c,parent,key)
        db=json.loads((ROOT/'resumed-activation-inputs'/f'unit{n}.json').read_bytes())
        arc=db['archive']
        assert r['unit']==n and r['requires_roundoff_review'] and not r['requires_recursive_replay']
        assert r['archive']==arc and r['database_sha256']==db['database']['sha256']
        pin=metadata_for(c.get_task(arc['task']),arc['key'])
        assert (pin['hash'],pin['content_size'])==(arc['sha256'],arc['bytes'])
        prior=dict(key=key,task=parent['id'],bytes=len(raw),sha256=digest(raw))
        rows.append(dict(unit=n,prior=prior,prior_task=parent['id'],prior_sha=digest(raw),archive=arc,
                         database=db['database'],manifest=PREFILTER,histories=r['late_histories'],
                         steps=r['logical_late_ci_steps'],prior_differing=r['non_bitwise_final_states']))
    return parent,rows


def main():
    c=CoverageReader()
    parent,rows=inputs(c)
    template=c.get_task(TEMPLATE)['script']['diff']
    src=build(template,rows,(ROOT/'project-acceptance-reference.json').read_text())
    pin=digest(src.encode())
    t=register_derived_task(c,parent,'V2V independent QR roundoff 50 59 sixteen processes '+pin[:12],'resumed_roundoff.py',src)
    save_once(RECORD,encoded(dict(task=t['id'],source_sha256=pin,units=rows,processes_per_unit=WIDTH,parent=parent['id'])))
    print(t['id'],t['status'],flush=True)
    if t['status']=='created':
        print('queue',enqueue_on_idle_four(c,t['id'],pool_hosts={'GPU4-A100':HOST}),flush=True)


if __name__=='__main__':main()
