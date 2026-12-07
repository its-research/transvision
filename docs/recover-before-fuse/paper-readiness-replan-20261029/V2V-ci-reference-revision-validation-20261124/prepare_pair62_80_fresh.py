"""Schedule the two optimized fresh-state replays behind the released A100 group."""
import ast
import base64
from datetime import datetime,timezone
import fcntl
import gzip
import json

from collect_revised_coverage import CoverageReader
from optimize_historical_quartet import runtime_files
from prepare_control_census import ROOT, WORKER, digest, encoded, idle_queue, register_derived_task, save_once
from start_revised_structure_causal import replace_once
from unit62_216 import source_verifier, REV
from unit62_collect_216 import FOLDER, make_entry

UNITS=(62,80)
TARGET='10.100.34.18-A100:gpu4,5,6,7'
QUEUE='GPU4-A100'
ENTRY='pair62_80_fresh.py'
RECORD=ROOT/'a100-pending-quartets-20261127/optimized-fresh-62-80.json'
MANIFEST='c7b1bcb9d9a7b4ad12992efb3a608c9fe9545ee43630df3cdd978518930bbc0b'


def build(c,parent):
    parent_reg=json.loads((ROOT/'a100-pending-quartets-20261127/historical-optimized.json').read_bytes())
    src=parent['script']['diff']
    assert parent['status']=='completed' and parent['id']==parent_reg['task'] and digest(src.encode())==parent_reg['source_sha256']
    node,=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.For) and ast.unparse(n.target)=='(name, text)']
    files=ast.literal_eval(node.iter.func.value)
    assert files==runtime_files()
    plans={str(n):json.loads((ROOT/f'unit{n}-216-followup/source-plan.json').read_bytes()) for n in UNITS}
    assert all(p['revision']==REV for p in plans.values())
    for p in plans.values():
        for ref in p['registered'].values():
            t=c.get_task(ref['task'])
            rec,=[a for a in t['execution']['artifacts'] if a['key']==ref['key']]
            assert rec['hash']==ref['sha256'] and rec['content_size']==ref['bytes']
    verified62=make_entry(FOLDER,REV)
    index=json.loads((ROOT/'revised-coverage-index.json').read_bytes())
    assert next(r for r in index['joined'] if r['unit']==62)==verified62
    control_source=(ROOT/'quartet_kernel_control.py').read_text()
    profile=json.loads((ROOT/'a100-pending-quartets-20261127/historical-packed-profile-readback.json').read_bytes())
    assert digest(control_source.encode())==profile['source_pins']['quartet_kernel_control.py']
    files['quartet_kernel_control.py']=control_source
    files['verify_62.py']=source_verifier()
    files['verify_80.py']=(ROOT/'unit80-216-followup/verify_sources.py').read_text()
    assert digest(files['verify_80.py'].encode())=='07fba5f375dc7b818c10ffd5c53de0a539c7e15667295d150f450a12ffce881f'
    for n in UNITS:
        key=f'verify_{n}.py'
        files[key]=replace_once(files[key],"plan['database']['bytes'] + 48 * 1024**3","plan['database']['bytes'] + 2 * 1024**3")
    files['decision.json']=(ROOT/'project-acceptance-reference.json').read_text()
    assert digest(files['decision.json'].encode())==REV
    # The original unit80 readback predates its roundoff review. Bind them through the separate verified source receipt.
    files['historical_fresh_driver.py']=replace_once(files['historical_fresh_driver.py'],
        "    assert readback['prior_ci_review_sha256'] == args.review","""    sources = json.loads((args.readback.parent.parent/'source-verified.json').read_bytes())
    assert sources['unit']==readback['unit'] and sources['revision']==args.reference and sources['database']==readback['database']
    assert sources['references']['archive-readback.json']['sha256']==file_sha256(args.readback)
    if readback['unit']==80:
        assert args.review==sources['references']['roundoff-review.json']['sha256']
    else:
        assert readback['unit']==62 and readback['prior_ci_review_sha256']==args.review""")
    packs={}
    for name,body in files.items():
        if name.endswith('.py'):compile(body,name,'exec')
        raw=body.encode()
        packs[name]=digest(raw),base64.b64encode(gzip.compress(raw,mtime=0)).decode()
    baseline=json.loads((FOLDER/'fresh-state.json').read_bytes())['result']
    fields=dict(PARALLEL_UNITS=UNITS,TARGET=TARGET,REV=REV,MANIFEST=MANIFEST,SEQUENCE=baseline['sequence'],
                EXPECTED_62=baseline,PROOF_62=verified62['sha256'],PLANS=plans,FILES=packs)
    header=[ast.get_source_segment(WORKER,n) for n in ast.parse(WORKER).body if isinstance(n,(ast.Import,ast.ImportFrom))
            or isinstance(n,ast.FunctionDef) and n.name=='checked_download']
    source='\n'.join(header+[f'{key} = {value!r}' for key,value in fields.items()]+[(ROOT/'pair62_80_fresh_worker.py').read_text()])
    compile(source,ENTRY,'exec')
    return source


def dispatch():
    c=CoverageReader()
    read=lambda tid:c._api('tasks.get_by_id',dict(task=tid))['task']
    parent=read(json.loads((ROOT/'a100-pending-quartets-20261127/historical-optimized.json').read_bytes())['task'])
    source=build(c,parent)
    pin=digest(source.encode())
    with (ROOT/'sample-task-registration.json').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        task=register_derived_task(c,parent,'V2V optimized independent fresh 62 80 A100 pair '+pin[:12],ENTRY,source)
        assert task['container']['image']==parent['container']['image']
        qs=c._api('queues.get_all',dict(page_size=200))['queues']
        q,=[q for q in qs if q['name']==QUEUE]
        if task['status']=='created':
            ws=c._api('workers.get_all',{})['workers']
            target,=[w for w in ws if w['id']==TARGET]
            assert any(l['id']==q['id'] for l in target['queues'])
            assert idle_queue(qs,ws,datetime.now(timezone.utc),pool_hosts={QUEUE:TARGET.split(':')[0]})==q['id']
            assert not target.get('task') and all(w.get('task') for w in ws if w['id']!=TARGET and
                                                   any(l['id']==q['id'] for l in w.get('queues',[])))
            assert c._api('tasks.enqueue',dict(task=task['id'],queue=q['id']))['queued']==1
        fresh=read(task['id'])
        assert fresh['status'] in ('queued','in_progress','completed') and fresh['execution']['queue']==q['id']
        save_once(RECORD,encoded(dict(task=task['id'],source_sha256=pin,parent=parent['id'],worker=TARGET,
                  queue=q['id'],units=UNITS,processes_per_unit=16,reference_sha256=REV)))
        print(task['id'],fresh['status'],TARGET,flush=True)


def status():
    from collect_revised_coverage import document
    from importlib.util import spec_from_file_location,module_from_spec
    reg=json.loads(RECORD.read_bytes())
    c=CoverageReader()
    task=c.get_task(reg['task'])
    src=task['script']['diff']
    assert digest(src.encode())==reg['source_sha256'] and task['parent']==reg['parent'] and task['script']['entry_point']==ENTRY
    values={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n,ast.Assign)}
    assert tuple(reg['units'])==values['PARALLEL_UNITS']==UNITS and values['REV']==REV
    if task['status'] not in ('created','queued'):
        assert task['last_worker']==reg['worker']==TARGET
    print(task['id'],task['status'],task.get('last_worker'),flush=True)
    keys={a['key'] for a in task['execution'].get('artifacts',[])}
    if 'pair-fresh-control' in keys:
        control,raw=document(c,task,'pair-fresh-control')
        assert control['task']==task['id'] and control['worker']==TARGET and control['processes_per_unit']==16
        dest=RECORD.parent/('fresh-62-80-'+task['id'])
        dest.mkdir(exist_ok=True)
        assert set(control['units'])=={'62','80'} and control['reference_sha256']==REV
        for n in UNITS:
            p=values['PLANS'][str(n)]
            source=control['units'][str(n)]['source']
            pair=control['units'][str(n)]['sample']
            assert source['database']==p['database'] and source['references']==p['registered'] and source['unit']==n
            assert pair['baseline']['result']==pair['optimized']['result'] and pair['optimized']['result']['state_count']==64
        save_once(dest/'pair-fresh-control.json',raw)
        for n in UNITS:
            key=f'unit{n}-independent-fresh_state'
            if key not in keys:
                assert task['status']!='completed'
                continue
            p=values['PLANS'][str(n)]
            receipt,body=document(c,task,key)
            binding=receipt['binding']
            assert receipt['task']==task['id'] and receipt['worker']==TARGET and receipt['control_sha256']==digest(raw)
            assert binding['kind']=='fresh_state' and binding['unit']==n and binding['reference_sha256']==REV
            assert binding['entry_sha256']==values['FILES']['historical_fresh_driver.py'][0]
            assert binding['readback_sha256']==p['registered']['archive-readback.json']['sha256']
            review=p['registered']['roundoff-review.json' if n==80 else 'historical-ci-review.json']
            assert binding['prior_ci_review_sha256']==review['sha256'] and binding['database_sha256']==p['database']['sha256']
            e=receipt['parallel_execution']
            assert e['workers_used']==16 and len({r['pid'] for r in e['shards']})==16 and e['rank_coverage_complete']
            assert e['source_sha256']==values['FILES']['parallel_fresh_state.py'][0]
            assert e['kernel_adapter_sha256']==values['FILES']['quartet_prefix_kernel.py'][0] and e['per_process_blas_threads_verified']
            spec=spec_from_file_location('pair_receipt_audit',ROOT/'unit80-216-followup/parallel_fresh_state.py')
            mod=module_from_spec(spec)
            spec.loader.exec_module(mod)
            r=mod.aggregate_shards(e['shards'],e['independent_row_coverage'],16,binding['database_sha256'])
            assert r==receipt['result'] and (r['states'],r['events'])==(p['expected_states'],p['events'])
            if n==62:
                assert receipt['comparison_with_216']['proof_sha256']==values['PROOF_62']
                assert receipt['comparison_with_216']['accepted_result']==values['EXPECTED_62']
            save_once(dest/(key+'.json'),body)
            print('verified receipt',n,r['states'],r['events'])
    logs=c._api('events.get_task_log',dict(task=task['id'],batch_size=3000,navigate_earlier=True,order='desc'))['events']
    progress={}
    stages={}
    for event in sorted(logs,key=lambda e:e['timestamp']):
        for line in event['msg'].splitlines():
            for tail in line.split('PAIR_STEP ')[1:]:
                # ClearML may split a long console event between API records.
                # Count only complete structured step messages.
                try:
                    obj,_=json.JSONDecoder().raw_decode(tail)
                except json.JSONDecodeError:
                    continue
                n=obj['unit']
                if obj['stage']!='fresh':
                    stages[n]=obj
                    continue
                rank=obj['rank']
                data=progress.setdefault(n,{}).setdefault(rank,dict(pid=obj['pid'],states=0,events=0))
                assert data['pid']==obj['pid']
                for k in ('states','events'):
                    data[k]=max(data[k],obj.get('progress',{}).get(k,0))
    for n in UNITS:
        ranks=progress.get(n,{})
        p=values['PLANS'][str(n)]
        print(n,'fresh' if ranks else stages.get(n,{}).get('stage','preparing'),len({r['pid'] for r in ranks.values()}),
              sum(r['states']>0 for r in ranks.values()),sum(r['states'] for r in ranks.values()),p['expected_states'],
              sum(r['events'] for r in ranks.values()),p['events'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    if parser.parse_args().status:
        status()
    else:
        dispatch()
