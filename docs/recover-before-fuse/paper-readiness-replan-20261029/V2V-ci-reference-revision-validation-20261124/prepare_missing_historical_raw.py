"""Re-establish archive, raw, and factor evidence for a reviewed direct historical unit."""
import argparse
import ast
import fcntl
import json
import textwrap
from prepare_control_census import ClearML, ROOT, digest, encoded, register_derived_task, save_once, enqueue_on_idle_four
from join_direct_historical_receipts import historical_source
from prepare_direct_ci_batches import CATALOG, CATALOG_SHA
from start_revised_structure_causal import replace_once
from start_revised_raw_factors import PARENT, POOLS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit',type=int,required=True)
    parser.add_argument('--dispatch',action='store_true')
    args=parser.parse_args()
    c=ClearML()
    recovery=ROOT.parent/'V2V-clearml-readbacks-20261124'/'historical-source-recovery'
    missing=json.loads((recovery/'units0-4-historical-source-bindings.json').read_bytes())['historical_units_still_without_recovered_six_source_bindings']
    n=args.unit
    assert n in missing and digest(CATALOG.read_bytes())==CATALOG_SHA
    from prepare_resumed_archive_readbacks import UNITS as RESUMED_ARCHIVES
    if n in RESUMED_ARCHIVES:
        from prepare_resumed_raw_factors import prepare
        prepare(c,semantics=False,dispatch=args.dispatch)
        return
    row,review=historical_source(c,n)
    if not review:
        print('no confirmed unchanged trajectory for unit',n);return
    r,review_task,review_sha=review
    case={k:v for k,v in row['case'].items() if k!='unit'}
    spec=dict(unit=n,spec=case,producer=row['producer'],archive=row['archive'],seal=row['seal'],database=row['database'],
              review_task=review_task['id'],review_sha256=review_sha)
    parent=c.get_task(PARENT)
    source=parent['script']['diff']
    reader=c.get_task('67175ab3dbe149a59d77606a8b710e8e')['script']['diff']
    start=reader.index("    with tarfile.open(tarpath,'r|gz')")
    end=reader.index('    result=dict(unit=unit',start)
    audit=textwrap.dedent(reader[start:end])
    audit=replace_once(audit,"u=pin['spec'];seed=", "u=unit;seed=")
    body="""from pathlib import PurePosixPath
from contextlib import closing
tarpath=slot/'registered.tar.gz'
download_registered(dict(task=pin['producer'],**pin['archive']),tarpath)
members={}
""" + audit + """
db_sha=sha(dbfile)
assert db_sha==pin['database']['sha256'] and dbfile.stat().st_size==pin['database']['bytes']
sealfile=slot/'registered-producer-seal.json'
download_registered(dict(task=pin['producer'],**pin['seal']),sealfile)
seal=read(sealfile)
assert seal['events']==len(expected)==unit['events'] and seal['transport_and_event_coverage_passed']
assert all(seal[k]==unit[k] for k in ('seed','sequence_id','delay_us'))
for name,entry in seal['files'].items():
    assert {key:members[name][key] for key in ('bytes','sha256')}==entry
evidence=dict(unit=num,producer=pin['producer'],archive=pin['archive'],database=members[dbfile.name],events=len(expected),
    factor_rows=u['expected_original_factor_rows'],all_event_ids_and_serialized_outputs_verified=True,
    prior_ci_review_task=pin['review_task'],prior_ci_review_sha256=pin['review_sha256'])
assert task.upload_artifact(f'unit{num}-independent-archive-readback',evidence,wait_on_upload=True)
"""
    begin=source.index('                previous=Task.get_task')
    end=source.index('                ckdir,scorer,binding=',begin)
    source=source[:begin]+textwrap.indent(body,' '*16)+source[end:]
    node,=[n for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='SPECS']
    lines=source.splitlines(True)
    lines[node.lineno-1:node.end_lineno]=['SPECS='+repr([spec])+'\n']
    source=''.join(lines)
    source=replace_once(source,"'seed1337','seed2027','seed3407'",repr('seed'+str(case['seed'])))
    workers=tuple(host+':'+cards for host in POOLS.values() for cards in ('gpu0,1,2,3','gpu4,5,6,7'))
    source=replace_once(source,"('ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7')",repr(workers))
    hosts=dict(POOLS)
    if n==52:
        step_source=(ROOT/'unit52_archive_steps.py').read_text()
        compile(step_source,'unit52_archive_steps.py','exec')
        # A real importable module is required for multiprocessing spawn.
        first=source.index("                    for n,col in [('audit.jsonl','audit')")
        last=source.index('                db_sha=sha(dbfile)',first)
        source=source[:first]+("""                    (slot/'unit52_archive_steps.py').write_text(STEPS)
                    sys.path.insert(0,str(slot))
                    from unit52_archive_steps import compare_streams
                    compare_streams(slot,dbfile,len(expected))
""".replace('write_text(STEPS)','write_text('+repr(step_source)+')'))+source[last:]
        hosts['GPU4-5090']='10.100.34.130-5090'
        source=replace_once(source,'assert worker in '+repr(workers),'assert worker in '+repr(workers+tuple(hosts['GPU4-5090']+':'+g for g in ('gpu0,1,2,3','gpu4,5,6,7'))))
    compile(source,'historical_raw.py','exec')
    pin=digest(source.encode())
    with (ROOT/'prepare_missing_historical_raw.py').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        t=register_derived_task(c,parent,f'V2V historical unit{n} recover raw factors '+pin[:14],'historical_raw.py',source)
        save_once(ROOT/f'historical-unit{n}-raw-task.json',encoded(dict(task=t['id'],source_sha256=pin,unit=n,
            database=row['database'],archive=row['archive'],review_sha256=review_sha)))
        print(t['id'],t['status'])
        if args.dispatch and t['status']=='created':
            from prepare_historical_raw_batch import placements
            batch=placements().get(n)
            if batch:
                print('covered by four-unit batch',batch['task'])
            else:
                print('queue',enqueue_on_idle_four(c,t['id'],pool_hosts=hosts))


if __name__=='__main__':main()
